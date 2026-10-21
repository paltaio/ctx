//! Checks that run before a supervisor starts. Each failure is a usage or
//! configuration error (exit 2).

use std::fmt;

use ctx_agent::config::{ConfigError, ConfigFile, Reader, ServeFlags};
use ctx_agent::log::Level;
use ctx_agent::supervisor::{Mode, Options};
use ctx_agent::token::{Token, TokenError};

use crate::cli::{Serve, Stdio};

#[derive(Debug)]
pub(crate) enum StartError {
    Config(ConfigError),
    Token(TokenError),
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
        }
    }
}

/// Loads the config file, applies the flags, resolves the state directory
/// and, with the listener on, creates or checks the token.
pub(crate) fn serve(args: &Serve) -> Result<Options, StartError> {
    let file = ConfigFile::locate(args.config.as_deref(), Reader::Supervisor)?;
    let config = file.load()?;
    let mut start = config.start;
    start.apply_serve_flags(ServeFlags {
        listen: args.listen.as_deref(),
        listen_external: args.listen_external,
        no_listen: args.no_listen,
        connect: args.connect.as_deref(),
    })?;
    let state_dir = start.state_dir(args.state_dir.as_deref())?;
    let token = if start.listen.enabled {
        Some(Token::load_or_create(file.dir())?)
    } else {
        None
    };
    Ok(Options {
        mode: Mode::Serve { token },
        config: file,
        start,
        live: config.live,
        state_dir,
        log_level: args.log_level.unwrap_or(Level::Info),
    })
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

    use super::*;

    fn serve_args(dir: &Path, extra: impl FnOnce(&mut Serve)) -> Serve {
        let mut args = Serve {
            config: Some(dir.join("etc/config.toml")),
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
            a.no_listen = true;
            a.connect = Some("ws://127.0.0.1:9/agents".into());
        });
        serve(&args).expect("connect-only start");
        assert!(!tmp.path().join("etc/token").exists());
    }

    #[test]
    fn serve_start_failures() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let external = serve_args(tmp.path(), |a| a.listen = Some("0.0.0.0:7420".into()));
        let err = serve(&external).expect_err("non-loopback needs --listen-external");
        assert_matches!(err, StartError::Config(ConfigError::NotLoopback(_)));
        assert!(
            err.to_string().contains("0.0.0.0:7420")
                && err.to_string().contains("--listen-external")
        );

        let nothing = serve_args(tmp.path(), |a| a.no_listen = true);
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
    }
}
