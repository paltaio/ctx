use std::assert_matches;
use std::os::unix::fs::PermissionsExt;

use tempfile::TempDir;

use super::*;
use crate::protocol::{CacheMode, Secret};

const PROFILE: &str =
    "[providers.a]\ndialect = \"chat\"\nbase_url = \"https://api.deepseek.com\"\n";

fn write(dir: &TempDir, name: &str, text: &str, mode: u32) -> PathBuf {
    let path = dir.path().join(name);
    let _ = fs::remove_file(&path);
    fs::write(&path, text).expect("write test file");
    fs::set_permissions(&path, fs::Permissions::from_mode(mode)).expect("chmod test file");
    path
}

fn file(path: &Path, reader: Reader) -> ConfigFile {
    ConfigFile::locate(Some(path), reader).expect("absolute path locates")
}

fn load(text: &str) -> Result<Config, ConfigError> {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = write(&dir, "config.toml", text, 0o600);
    file(&path, Reader::Supervisor).load()
}

/// The dotted key and reason of a value error.
fn invalid(text: &str) -> (String, String) {
    match load(text) {
        Err(ConfigError::Invalid { key, reason, .. }) => (key, reason),
        other => unreachable!("expected a value error for {text:?}, got {other:?}"),
    }
}

#[test]
fn missing_file_gives_the_defaults() {
    let dir = tempfile::tempdir().expect("temp dir");
    let absent = dir.path().join("absent/config.toml");
    let implicit = ConfigFile {
        path: absent.clone(),
        reader: Reader::Supervisor,
        explicit: false,
    };
    let config = implicit.load().expect("missing default file is valid");
    assert_eq!(config, Config::default());
    assert_eq!(config.start.listen.addr.to_string(), "127.0.0.1:7420");
    assert!(config.start.listen.enabled && !config.start.listen.external);
    assert_eq!(config.start.limits.max_frame_bytes, 8_388_608);
    assert_eq!(config.start.limits.turn_max_s, 21_600);
    assert_eq!(config.start.limits.max_steps_per_turn, 1000);
    assert_eq!(config.start.limits.thread_stack_bytes, 262_144);
    assert_eq!(config.start.limits.history_readers, None);
    assert_eq!(config.live.cache_ttl, CacheTtl::FiveMinutes);
    assert!(!config.live.subagents);
    assert_eq!(config.live.compaction.percent, 85);
    assert_eq!(config.live.retry.max_attempts, 10);
    assert_eq!(config.update.public_key_warning(), None);

    let err = file(&absent, Reader::Supervisor)
        .load()
        .expect_err("explicit --config must exist");
    assert_matches!(
        err,
        ConfigError::Read { ref source, .. } if source.kind() == io::ErrorKind::NotFound
    );
    assert!(
        err.to_string().contains(&*absent.to_string_lossy()),
        "{err}"
    );
}

#[test]
fn full_file_loads() {
    let text = r#"
state_dir = "/userdata/ctx-agent"
default_provider = "anthropic"
default_cwd = "/root"
show_reasoning = false
subagents = true
resume_on_start = true
cache_ttl = "1h"

[listen]
enabled = true
addr = "[::1]:7420"
external = false

[connect]
url = "wss://fleet.example/agents/connect"
id = "glkvm-01"
headers = { Authorization = "Bearer x" }
allow_http = false

[limits]
max_connections = 4
max_frame_bytes = 1048576
max_store_bytes = 8388608
history_readers = 3
max_depth = 0
thread_stack_bytes = 65536

[retry]
max_attempts = 1

[compaction]
percent = 100
keep_recent_tokens = 0

[update]
url = "https://example.invalid/ctx-agent/manifest.json"
allow_http = false
public_key = "ed25519:abc"

[providers.anthropic]
dialect = "anthropic"
base_url = "https://api.anthropic.com"
api_key_env = "ANTHROPIC_API_KEY"
auth = "bearer"
default_model = "claude-sonnet-5-5"

[providers.openai]
dialect = "responses"
base_url = "https://api.openai.com/v1"
api_key_file = "/etc/ctx-agent/openai.key"

[providers.deepseek]
dialect = "chat"
base_url = "https://api.deepseek.com"
api_key = "sk-literal"
headers = { X-Title = "glkvm" }
[providers.deepseek.models."deepseek-*"]
window = 128000
cache = "chat_cache_control"

[providers.ollama]
dialect = "chat"
base_url = "http://localhost:11434/v1"
[providers.ollama.capabilities]
window = 32768
efforts = ["none", "low"]
"#;
    let config = load(text).expect("full file is valid");
    assert_eq!(config.start.state_dir, Some("/userdata/ctx-agent".into()));
    assert_eq!(config.start.listen.addr.to_string(), "[::1]:7420");
    assert_eq!(config.start.connect.headers["Authorization"], "Bearer x");
    assert_eq!(config.start.limits.max_store_bytes, Some(8_388_608));
    assert_eq!(config.start.limits.history_readers, Some(3));
    assert_eq!(config.start.limits.max_depth, 0);
    assert_eq!(config.live.default_provider.as_deref(), Some("anthropic"));
    assert!(!config.live.show_reasoning);
    assert!(config.live.subagents);
    assert_eq!(config.live.cache_ttl, CacheTtl::OneHour);
    assert_eq!(config.live.compaction.percent, 100);
    let p = &config.live.providers;
    assert_eq!(p.len(), 4);
    assert_eq!(
        p["anthropic"].key,
        Some(KeySource::Env("ANTHROPIC_API_KEY".into()))
    );
    assert_eq!(p["anthropic"].auth, Some(Auth::Bearer));
    assert_eq!(
        p["openai"].key,
        Some(KeySource::File("/etc/ctx-agent/openai.key".into()))
    );
    assert_eq!(
        p["deepseek"].models["deepseek-*"].cache,
        Some(CacheMode::ChatCacheControl)
    );
    assert_eq!(p["ollama"].key, None);
    assert_eq!(
        p["ollama"].capabilities.as_ref().and_then(|c| c.window),
        Some(32768)
    );
    assert_eq!(
        config.update.public_key_warning(),
        Some("warning: update.public_key is set; this version does not verify signatures")
    );
}

#[test]
fn bad_toml_names_the_line() {
    let err = load("show_reasoning = true\nlimits = = 1\n").expect_err("bad TOML");
    let ConfigError::Syntax { line, .. } = &err else {
        unreachable!("expected a syntax error, got {err:?}");
    };
    assert_eq!(*line, 2);
    let message = err.to_string();
    assert!(message.contains("config.toml: line 2"), "{message}");
    assert!(!message.contains('\n'), "{message}");
    assert_matches!(load("a = 1\na = 2\n"), Err(ConfigError::Syntax { .. }));
}

#[test]
fn unknown_keys_name_their_dotted_path() {
    for (text, key) in [
        ("colour = 1\n", "colour"),
        ("[limits]\nmax_conections = 4\n", "limits.max_conections"),
        ("[listen]\nport = 1\n", "listen.port"),
        ("[update]\nchannel = \"beta\"\n", "update.channel"),
        (
            &format!("{PROFILE}api_kye = \"k\"\n"),
            "providers.a.api_kye",
        ),
        (
            &format!("{PROFILE}[providers.a.capabilities]\nwindw = 1\n"),
            "providers.a.capabilities.windw",
        ),
        (
            &format!("{PROFILE}[providers.a.models.\"x-*\"]\nbogus = true\n"),
            "providers.a.models.\"x-*\".bogus",
        ),
    ] {
        assert_eq!(
            invalid(text),
            (key.to_owned(), "unknown key".to_owned()),
            "{text}"
        );
    }
    let err = load("colour = 1\n").expect_err("unknown key");
    assert!(
        err.to_string()
            .ends_with("config.toml: colour: unknown key"),
        "{err}"
    );
}

#[test]
fn profile_names_are_checked() {
    let profile =
        |name: &str| format!("[providers.{name}]\ndialect = \"chat\"\nbase_url = \"https://h\"\n");
    assert_eq!(invalid(&profile("\"a.b\"")).0, "providers.\"a.b\"");
    let (key, reason) = invalid(&profile("inline"));
    assert_eq!(key, "providers.inline");
    assert!(reason.contains("inline"), "{reason}");
    assert!(load(&profile("open-router_2")).is_ok());
    assert_eq!(
        invalid("[providers.a]\nbase_url = \"https://h\"\n").1,
        "dialect is required"
    );
    assert_eq!(
        invalid("[providers.a]\ndialect = \"chat\"\n").1,
        "base_url is required"
    );
    assert_eq!(
        invalid("[providers.a]\ndialect = \"soap\"\nbase_url = \"https://h\"\n").0,
        "providers.a.dialect"
    );
}

#[test]
fn values_out_of_range_or_of_the_wrong_type_are_refused() {
    for (text, key, reason) in [
        (
            "[limits]\nmax_connections = 0\n",
            "limits.max_connections",
            "0 is out of range (1 to 4294967295)",
        ),
        (
            "[limits]\nmax_workers = 4294967296\n",
            "limits.max_workers",
            "4294967296 is out of range (1 to 4294967295)",
        ),
        (
            "[limits]\nworker_idle_s = -1\n",
            "limits.worker_idle_s",
            "-1 is out of range (0 to 4294967295)",
        ),
        (
            "[limits]\nmax_frame_bytes = 1048575\n",
            "limits.max_frame_bytes",
            "1048575 is out of range (1048576 to 9007199254740991)",
        ),
        (
            "[limits]\nmax_store_bytes = 9007199254740992\n",
            "limits.max_store_bytes",
            "9007199254740992 is out of range (1 to 9007199254740991)",
        ),
        (
            "[limits]\nhistory_readers = 0\n",
            "limits.history_readers",
            "0 is out of range (1 to 4294967295)",
        ),
        (
            "[limits]\nthread_stack_bytes = 4096\n",
            "limits.thread_stack_bytes",
            "4096 is out of range (65536 to 9007199254740991)",
        ),
        (
            "[limits]\nturn_max_s = 1.5\n",
            "limits.turn_max_s",
            "expected an integer, found a float",
        ),
        (
            "[retry]\nmax_attempts = 0\n",
            "retry.max_attempts",
            "0 is out of range (1 to 4294967295)",
        ),
        (
            "[compaction]\npercent = 101\n",
            "compaction.percent",
            "101 is out of range (1 to 100)",
        ),
        (
            "[compaction]\npercent = 0\n",
            "compaction.percent",
            "0 is out of range (1 to 100)",
        ),
        (
            "show_reasoning = \"yes\"\n",
            "show_reasoning",
            "expected a boolean, found a string",
        ),
        (
            "cache_ttl = \"10m\"\n",
            "cache_ttl",
            "expected \"5m\" or \"1h\"",
        ),
        (
            "limits = 4\n",
            "limits",
            "expected a table, found an integer",
        ),
        (
            "[listen]\naddr = \"localhost:7420\"\n",
            "listen.addr",
            "expected an IP socket address such as 127.0.0.1:7420 or [::1]:7420",
        ),
        (
            "state_dir = \"~/state\"\n",
            "state_dir",
            "must be an absolute path",
        ),
        (
            "default_cwd = \"root\"\n",
            "default_cwd",
            "must be an absolute path",
        ),
        (
            "default_provider = \"a\"\n",
            "default_provider",
            "no profile named \"a\" in this file",
        ),
    ] {
        assert_eq!(invalid(text), (key.to_owned(), reason.to_owned()), "{text}");
    }
}

#[test]
fn capability_numbers_and_values_are_checked_per_key() {
    let caps = |body: &str| format!("{PROFILE}[providers.a.capabilities]\n{body}\n");
    for (body, key) in [
        ("window = 0", "providers.a.capabilities.window"),
        (
            "max_output = 9007199254740992",
            "providers.a.capabilities.max_output",
        ),
        ("max_tokens = 1.0", "providers.a.capabilities.max_tokens"),
        ("thinking = \"maybe\"", "providers.a.capabilities.thinking"),
        ("efforts = [\"turbo\"]", "providers.a.capabilities.efforts"),
        ("binding = 1", "providers.a.capabilities.binding"),
        ("compact_at = -1", "providers.a.capabilities.compact_at"),
        (
            "compact_at = 9007199254740992",
            "providers.a.capabilities.compact_at",
        ),
    ] {
        assert_eq!(invalid(&caps(body)).0, key, "{body}");
    }
    assert!(
        load(&caps(
            "window = 9007199254740991\nmax_tokens = 1\ncompact_at = 0"
        ))
        .is_ok()
    );
    let loaded = load(&caps("compact_at = 200000")).expect("compact_at");
    assert_eq!(
        loaded.live.providers["a"]
            .capabilities
            .as_ref()
            .expect("caps")
            .compact_at,
        Some(200_000)
    );
}

#[test]
fn urls_follow_the_plain_text_rule() {
    let profile = |url: &str, extra: &str| {
        format!("[providers.a]\ndialect = \"chat\"\nbase_url = \"{url}\"\n{extra}")
    };
    let (key, reason) = invalid(&profile("http://10.0.0.5:11434/v1", ""));
    assert_eq!(key, "providers.a.base_url");
    assert_eq!(reason, "http needs a loopback host or allow_http = true");
    assert!(load(&profile("http://10.0.0.5:11434/v1", "allow_http = true\n")).is_ok());

    assert_eq!(
        invalid("[connect]\nurl = \"ws://fleet.example/c\"\n").0,
        "connect.url"
    );
    assert!(load("[connect]\nurl = \"ws://fleet.example/c\"\nallow_http = true\n").is_ok());

    let update =
        load("[update]\nurl = \"not a url\"\n").expect("update.url is not checked at load");
    assert_eq!(update.update.url.as_deref(), Some("not a url"));
}

#[test]
fn a_connect_url_with_user_info_is_refused_without_echoing_it() {
    let (key, reason) = invalid("[connect]\nurl = \"wss://agent:s3cret@fleet.example/c\"\n");
    assert_eq!(key, "connect.url");
    assert!(
        !reason.contains("s3cret") && !reason.contains("fleet.example"),
        "{reason}"
    );

    let err = load("")
        .expect("empty file")
        .start
        .apply_serve_flags(ServeFlags {
            listen: ListenFlags::Off,
            connect: Some("ws://agent:s3cret@127.0.0.1:9/c"),
        })
        .expect_err("user info in --connect");
    assert_matches!(
        err,
        ConfigError::Flag {
            flag: "--connect",
            ..
        }
    );
    let text = err.to_string();
    assert!(
        text.starts_with("--connect: ") && !text.contains("s3cret"),
        "{text}"
    );
}

#[test]
fn headers_and_connect_id_are_checked() {
    for (text, key) in [
        (
            "[connect]\nheaders = { \"X A\" = \"v\" }\n",
            "connect.headers.\"X A\"",
        ),
        ("[connect]\nheaders = { X-A = 1 }\n", "connect.headers.X-A"),
        ("[connect]\nid = \"glkvm\\r\\nX-Evil: 1\"\n", "connect.id"),
        (
            &format!("{PROFILE}headers = {{ X-Title = \"a\\nb\" }}\n"),
            "providers.a.headers.X-Title",
        ),
        (
            "[connect]\nheaders = { X-A = \"1\", x-a = \"2\" }\n",
            "connect.headers.x-a",
        ),
        (
            &format!("{PROFILE}headers = {{ X-TITLE = \"a\", X-Title = \"b\" }}\n"),
            "providers.a.headers.X-Title",
        ),
    ] {
        assert_eq!(invalid(text).0, key, "{text}");
    }
    let err = load(&format!(
        "{PROFILE}headers = {{ Authorization = \"Bearer s3cret\\n\" }}\n"
    ))
    .expect_err("bad header value");
    assert!(!err.to_string().contains("s3cret"), "{err}");
}

#[test]
fn a_profile_sets_at_most_one_key_source() {
    for extra in [
        "api_key = \"k\"\napi_key_env = \"K\"\n",
        "api_key_env = \"K\"\napi_key_file = \"/k\"\n",
        "api_key = \"k\"\napi_key_file = \"/k\"\n",
    ] {
        let (key, reason) = invalid(&format!("{PROFILE}{extra}"));
        assert_eq!(key, "providers.a");
        assert_eq!(
            reason,
            "set at most one of api_key, api_key_env and api_key_file"
        );
    }
    assert_eq!(
        invalid(&format!("{PROFILE}api_key_file = \"key\"\n")).0,
        "providers.a.api_key_file"
    );
}

#[test]
fn failed_reload_keeps_the_last_good_settings() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = write(
        &dir,
        "config.toml",
        &format!("show_reasoning = false\n{PROFILE}"),
        0o600,
    );
    let config_file = file(&path, Reader::Supervisor);
    let mut live = config_file.load().expect("good file").live;
    let good = live.clone();
    assert!(live.providers.contains_key("a"));

    fs::write(&path, "show_reasoning = maybe\n").expect("rewrite");
    let err = config_file.reload(&mut live).expect_err("bad file");
    assert!(err.to_string().contains(&*path.to_string_lossy()), "{err}");
    assert_eq!(live, good);

    fs::write(&path, "[limits]\nmax_workers = 0\n").expect("rewrite");
    assert_matches!(
        config_file.reload(&mut live),
        Err(ConfigError::Invalid { .. })
    );
    assert_eq!(live, good);

    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).expect("chmod");
    assert_matches!(config_file.reload(&mut live), Err(ConfigError::Exposed(_)));
    assert_eq!(live, good);

    fs::write(
        &path,
        "[limits]\nmax_workers = 1\n[retry]\nmax_attempts = 2\n",
    )
    .expect("rewrite");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).expect("chmod");
    config_file.reload(&mut live).expect("good file again");
    assert_eq!(live.retry.max_attempts, 2);
    assert!(live.providers.is_empty() && live.show_reasoning);

    fs::remove_file(&path).expect("delete");
    live = good;
    config_file
        .reload(&mut live)
        .expect("a deleted file is valid");
    assert_eq!(live, Live::default());
}

#[test]
fn config_permissions_are_checked_by_the_supervisor_only() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = write(&dir, "config.toml", PROFILE, 0o600);
    assert!(file(&path, Reader::Supervisor).load().is_ok());
    let path = write(&dir, "config.toml", PROFILE, 0o640);
    let err = file(&path, Reader::Supervisor)
        .load()
        .expect_err("exposed config");
    assert_matches!(
        &err,
        ConfigError::Exposed(Exposed {
            problem: Exposure::Mode(0o640),
            ..
        })
    );
    let message = err.to_string();
    assert!(
        message.contains("chmod 600") && message.contains(&*path.to_string_lossy()),
        "{message}"
    );
    assert!(file(&path, Reader::Update).load().is_ok());
}

#[test]
fn group_or_other_bits_and_foreign_owners_are_refused() {
    assert_eq!(exposure(0o100_600, 1000, 1000), None);
    assert_eq!(exposure(0o100_400, 0, 0), None);
    assert_eq!(exposure(0o100_640, 0, 0), Some(Exposure::Mode(0o640)));
    assert_eq!(exposure(0o100_604, 0, 0), Some(Exposure::Mode(0o604)));
    assert_eq!(exposure(0o100_660, 0, 0), Some(Exposure::Mode(0o660)));
    assert_eq!(
        exposure(0o100_600, 1000, 0),
        Some(Exposure::Owner {
            owner: 1000,
            uid: 0
        })
    );
    assert_eq!(exposure(0o100_644, 1000, 0), Some(Exposure::Mode(0o644)));
    assert_eq!(exposure(0o100_601, 0, 0), Some(Exposure::Mode(0o601)));
}

fn profile_with(key: Option<KeySource>) -> Profile {
    Profile {
        dialect: Dialect::Chat,
        base_url: "https://api.deepseek.com".into(),
        allow_http: false,
        key,
        auth: None,
        headers: BTreeMap::new(),
        default_model: None,
        capabilities: None,
        models: BTreeMap::new(),
    }
}

#[test]
fn literal_and_environment_keys_resolve_on_use() {
    let none = |_: &str| None;
    let resolved = profile_with(None).resolve_with("a", none).expect("keyless");
    assert_eq!(resolved.api_key, None);
    assert_eq!(resolved.base_url, "https://api.deepseek.com");
    let literal = profile_with(Some(KeySource::Literal(Secret::new("sk-1"))));
    assert_eq!(
        literal.resolve_with("a", none).expect("literal").api_key,
        Some(Secret::new("sk-1"))
    );

    let env = profile_with(Some(KeySource::Env("DEEPSEEK_API_KEY".into())));
    let got = env
        .resolve_with("a", |var| {
            (var == "DEEPSEEK_API_KEY").then(|| "sk-env".into())
        })
        .expect("set variable");
    assert_eq!(got.api_key.as_ref().map(Secret::expose), Some("sk-env"));
    let err = env.resolve_with("deep", none).expect_err("unset");
    assert_matches!(&err.kind, KeyErrorKind::EnvUnset { var } if var == "DEEPSEEK_API_KEY");
    assert_eq!(
        err.to_string(),
        "profile deep: environment variable DEEPSEEK_API_KEY is not set"
    );
    let err = env
        .resolve_with("a", |_| Some(OsString::new()))
        .expect_err("empty");
    assert_matches!(err.kind, KeyErrorKind::EnvEmpty { .. });
}

#[test]
fn debug_output_leaves_out_keys_and_header_values() {
    let text = format!(
        "[connect]\nurl = \"wss://fleet.example/agents/connect\"\n\
         headers = {{ Authorization = \"Bearer connect-secret\" }}\n\
         {PROFILE}api_key = \"sk-profile-secret\"\n\
         headers = {{ Authorization = \"Bearer header-secret\" }}\n"
    );
    let config = load(&text).expect("valid file");
    let provider = config.live.providers["a"]
        .resolve_with("a", |_| None)
        .expect("literal key");
    assert_eq!(provider.api_key, Some(Secret::new("sk-profile-secret")));
    for debug in [format!("{config:?}"), format!("{provider:?}")] {
        assert!(debug.contains("Authorization"), "{debug}");
        for secret in ["connect-secret", "sk-profile-secret", "header-secret"] {
            assert!(!debug.contains(secret), "{debug}");
        }
    }
}

#[test]
fn key_files_resolve_to_their_first_line() {
    let dir = tempfile::tempdir().expect("temp dir");
    let resolve = |text: &str, bits: u32| {
        let path = write(&dir, "openai.key", text, bits);
        profile_with(Some(KeySource::File(path))).resolve_with("openai", |_| None)
    };
    for text in [
        "sk-file",
        "sk-file\n",
        "sk-file\r\n",
        "sk-file\nsecond line\n",
    ] {
        let got = resolve(text, 0o600).expect("key file");
        assert_eq!(
            got.api_key.as_ref().map(Secret::expose),
            Some("sk-file"),
            "{text:?}"
        );
    }
    for text in ["", "\n", "\r\n"] {
        assert_matches!(
            resolve(text, 0o600).map_err(|e| e.kind),
            Err(KeyErrorKind::FileEmpty { .. })
        );
    }
    let err = resolve("sk-file-secret\n", 0o644).expect_err("exposed key file");
    assert_matches!(
        &err.kind,
        KeyErrorKind::FileExposed(Exposed {
            problem: Exposure::Mode(0o644),
            ..
        })
    );
    let message = err.to_string();
    assert!(
        message.starts_with("profile openai: ") && message.contains("chmod 600"),
        "{message}"
    );
    assert!(!message.contains("sk-file-secret"), "{message}");

    let missing = profile_with(Some(KeySource::File(dir.path().join("absent.key"))));
    let err = missing
        .resolve_with("openai", |_| None)
        .expect_err("missing key file");
    assert_matches!(&err.kind, KeyErrorKind::FileRead { error, .. } if error.kind() == io::ErrorKind::NotFound);
}

#[test]
fn serve_flags_override_the_file() {
    let start = |text: &str| load(text).expect("valid file").start;

    let mut s = start("[listen]\nenabled = false\naddr = \"127.0.0.1:1\"\n");
    s.apply_serve_flags(ServeFlags {
        listen: ListenFlags::On {
            addr: "[::1]:7421".parse().expect("socket address"),
            external: false,
        },
        ..ServeFlags::default()
    })
    .expect("--listen enables the listener");
    assert!(s.listen.enabled);
    assert_eq!(s.listen.addr.to_string(), "[::1]:7421");

    let mut s = start("");
    s.apply_serve_flags(ServeFlags {
        listen: ListenFlags::Off,
        connect: Some("wss://fleet.example/c"),
    })
    .expect("connect only");
    assert!(!s.listen.enabled);
    assert_eq!(
        s.connect.url.as_ref().map(WsUrl::as_str),
        Some("wss://fleet.example/c")
    );

    let mut s = start("[connect]\nurl = \"wss://a.example/c\"\n");
    s.apply_serve_flags(ServeFlags {
        connect: Some("ws://127.0.0.1:9/c"),
        ..ServeFlags::default()
    })
    .expect("--connect replaces connect.url");
    assert_eq!(
        s.connect.url.as_ref().map(WsUrl::as_str),
        Some("ws://127.0.0.1:9/c")
    );

    let mut s = start("");
    s.apply_serve_flags(ServeFlags {
        listen: ListenFlags::On {
            addr: "0.0.0.0:7420".parse().expect("socket address"),
            external: true,
        },
        ..ServeFlags::default()
    })
    .expect("external listener");
    assert!(s.listen.external);

    let mut s = start("[listen]\naddr = \"192.168.1.5:7420\"\n");
    s.apply_serve_flags(ServeFlags {
        listen: ListenFlags::External,
        ..ServeFlags::default()
    })
    .expect("--listen-external alone");
    assert!(s.listen.enabled && s.listen.external);
}

#[test]
fn serve_flag_errors() {
    fn apply(text: &str, flags: ServeFlags<'_>) -> Result<(), ConfigError> {
        load(text)
            .expect("valid file")
            .start
            .apply_serve_flags(flags)
    }
    let flags = ServeFlags::default;
    assert_matches!(
        apply(
            "",
            ServeFlags {
                connect: Some("ws://fleet.example/c"),
                ..flags()
            }
        ),
        Err(ConfigError::Flag {
            flag: "--connect",
            ..
        })
    );
    assert!(
        apply(
            "[connect]\nallow_http = true\n",
            ServeFlags {
                connect: Some("ws://fleet.example/c"),
                ..flags()
            }
        )
        .is_ok()
    );
    assert_matches!(
        apply("[listen]\naddr = \"192.168.1.5:7420\"\n", flags()),
        Err(ConfigError::NotLoopback(_))
    );
    assert!(
        apply(
            "[listen]\naddr = \"192.168.1.5:7420\"\nexternal = true\n",
            flags()
        )
        .is_ok()
    );
    assert_matches!(
        apply(
            "",
            ServeFlags {
                listen: ListenFlags::Off,
                ..flags()
            }
        ),
        Err(ConfigError::NothingToServe)
    );
    assert_matches!(
        apply("[listen]\nenabled = false\n", flags()),
        Err(ConfigError::NothingToServe)
    );
}

#[test]
fn default_locations_follow_uid_and_xdg() {
    fn at(
        root: bool,
        pairs: &'static [(&'static str, &'static str)],
        defaults: &Defaults,
    ) -> Result<PathBuf, ConfigError> {
        let var = |var: &str| {
            pairs
                .iter()
                .find(|(k, _)| *k == var)
                .map(|(_, v)| OsString::from(v))
        };
        default_location(root, var, defaults)
    }
    assert_eq!(
        at(true, &[], &DEFAULT_CONFIG).expect("root"),
        PathBuf::from("/etc/ctx-agent/config.toml")
    );
    assert_eq!(
        at(true, &[], &DEFAULT_STATE).expect("root"),
        PathBuf::from("/var/lib/ctx-agent")
    );
    assert_eq!(
        at(
            false,
            &[("XDG_CONFIG_HOME", "/x"), ("HOME", "/h")],
            &DEFAULT_CONFIG
        )
        .expect("xdg"),
        PathBuf::from("/x/ctx-agent/config.toml")
    );
    assert_eq!(
        at(
            false,
            &[("XDG_CONFIG_HOME", "rel"), ("HOME", "/h")],
            &DEFAULT_CONFIG
        )
        .expect("home"),
        PathBuf::from("/h/.config/ctx-agent/config.toml")
    );
    assert_eq!(
        at(false, &[("HOME", "/h")], &DEFAULT_STATE).expect("home"),
        PathBuf::from("/h/.local/state/ctx-agent")
    );
    assert_matches!(
        at(false, &[], &DEFAULT_CONFIG),
        Err(ConfigError::NoHome { flag: "--config" })
    );

    let located =
        ConfigFile::locate(Some(Path::new("conf/a.toml")), Reader::Update).expect("relative");
    assert!(located.path().is_absolute() && located.path().ends_with("conf/a.toml"));
    assert!(located.dir().ends_with("conf"));
    let start = Start {
        state_dir: Some("/s".into()),
        ..Start::default()
    };
    assert_eq!(
        start.state_dir(None).expect("file value"),
        PathBuf::from("/s")
    );
    assert!(
        start
            .state_dir(Some(Path::new("rel")))
            .expect("flag")
            .is_absolute()
    );
}
