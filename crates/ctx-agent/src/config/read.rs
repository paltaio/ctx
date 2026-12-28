//! Reads a parsed TOML table into a [`Config`]. The first key that is
//! unknown or fails its check is reported by its dotted path.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::PathBuf;

use serde::de::{self, Deserialize, DeserializeOwned, Deserializer, Visitor};
use toml::{Table, Value};

use super::check;
use super::{
    CacheTtl, Compaction, Config, Connect, KeySource, Limits, Listen, Profile, Retry,
    SOCKET_ADDR_EXPECTED, Update,
};
use crate::protocol::{Capabilities, MAX_SAFE_INTEGER, Secret};

/// The path of a key that is unknown or fails its check, and why. Boxed so
/// results stay small.
#[derive(Debug)]
pub(super) struct Invalid(pub(super) Box<(String, String)>);

type Result<T> = std::result::Result<T, Invalid>;

fn invalid(key: &str, reason: impl Into<String>) -> Invalid {
    Invalid(Box::new((key.to_owned(), reason.into())))
}

fn unknown(key: &str) -> Invalid {
    invalid(key, "unknown key")
}

/// Appends `key` to a dotted path, quoting it when it is not a bare key.
fn join(parent: &str, key: &str) -> String {
    let bare = !key.is_empty()
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    let key = if bare {
        key.to_owned()
    } else {
        format!("{key:?}")
    };
    if parent.is_empty() {
        key
    } else {
        format!("{parent}.{key}")
    }
}

pub(super) fn config(table: Table) -> Result<Config> {
    let mut config = Config::default();
    let mut default_provider = None;
    for (key, value) in table {
        let path = join("", &key);
        match key.as_str() {
            "state_dir" => config.start.state_dir = Some(absolute_path(&path, value)?),
            "default_provider" => default_provider = Some(string(&path, value)?),
            "default_cwd" => config.live.default_cwd = Some(absolute_path(&path, value)?),
            "show_reasoning" => config.live.show_reasoning = boolean(&path, value)?,
            "subagents" => config.live.subagents = boolean(&path, value)?,
            "resume_on_start" => config.start.resume_on_start = boolean(&path, value)?,
            "cache_ttl" => config.live.cache_ttl = cache_ttl(&path, value)?,
            "listen" => config.start.listen = listen(&path, value)?,
            "connect" => config.start.connect = connect(&path, value)?,
            "limits" => config.start.limits = limits(&path, value)?,
            "retry" => config.live.retry = retry(&path, value)?,
            "compaction" => config.live.compaction = compaction(&path, value)?,
            "update" => config.update = update(&path, value)?,
            "providers" => config.live.providers = providers(&path, value)?,
            _ => return Err(unknown(&path)),
        }
    }
    if let Some(name) = default_provider {
        if !config.live.providers.contains_key(&name) {
            return Err(invalid(
                "default_provider",
                format!("no profile named {name:?} in this file"),
            ));
        }
        config.live.default_provider = Some(name);
    }
    Ok(config)
}

fn listen(key: &str, value: Value) -> Result<Listen> {
    let mut listen = Listen::default();
    for (name, value) in table(key, value)? {
        let path = join(key, &name);
        match name.as_str() {
            "enabled" => listen.enabled = boolean(&path, value)?,
            "addr" => listen.addr = socket_addr(&path, value)?,
            "external" => listen.external = boolean(&path, value)?,
            _ => return Err(unknown(&path)),
        }
    }
    Ok(listen)
}

fn connect(key: &str, value: Value) -> Result<Connect> {
    let mut connect = Connect::default();
    let mut url = None;
    for (name, value) in table(key, value)? {
        let path = join(key, &name);
        match name.as_str() {
            "url" => url = Some(string(&path, value)?),
            "id" => {
                let id = string(&path, value)?;
                check::check_header_value(&id).map_err(|e| invalid(&path, e.to_string()))?;
                connect.id = Some(id);
            }
            "headers" => connect.headers = headers(&path, value)?,
            "allow_http" => connect.allow_http = boolean(&path, value)?,
            _ => return Err(unknown(&path)),
        }
    }
    if let Some(url) = url {
        let checked = check::check_ws_url(&url, connect.allow_http)
            .map_err(|e| invalid(&join(key, "url"), e.to_string()))?;
        connect.url = Some(checked);
    }
    Ok(connect)
}

fn limits(key: &str, value: Value) -> Result<Limits> {
    let mut l = Limits::default();
    for (name, value) in table(key, value)? {
        let path = join(key, &name);
        let p = path.as_str();
        match name.as_str() {
            "max_connections" => l.max_connections = u32_from(p, &value, 1)?,
            "max_workers" => l.max_workers = u32_from(p, &value, 1)?,
            "max_live_workers" => l.max_live_workers = u32_from(p, &value, 1)?,
            "worker_idle_s" => l.worker_idle_s = u32_from(p, &value, 0)?,
            "max_outstanding_requests" => l.max_outstanding_requests = u32_from(p, &value, 1)?,
            "max_queued_inputs" => l.max_queued_inputs = u32_from(p, &value, 1)?,
            "max_frame_bytes" => l.max_frame_bytes = u64_from(p, &value, 1 << 20)?,
            "outbound_queue_bytes" => l.outbound_queue_bytes = u64_from(p, &value, 1)?,
            "turn_max_s" => l.turn_max_s = u32_from(p, &value, 1)?,
            "max_steps_per_turn" => l.max_steps_per_turn = u32_from(p, &value, 1)?,
            "max_store_bytes" => l.max_store_bytes = Some(u64_from(p, &value, 1)?),
            "history_readers" => l.history_readers = Some(u32_from(p, &value, 1)?),
            "max_depth" => l.max_depth = u32_from(p, &value, 0)?,
            "max_live_children" => l.max_live_children = u32_from(p, &value, 0)?,
            "max_tree_spawns" => l.max_tree_spawns = u32_from(p, &value, 0)?,
            "max_event_turns_per_hour" => l.max_event_turns_per_hour = u32_from(p, &value, 0)?,
            "thread_stack_bytes" => {
                l.thread_stack_bytes = u64_from(p, &value, super::MIN_THREAD_STACK_BYTES)?;
            }
            _ => return Err(unknown(p)),
        }
    }
    Ok(l)
}

fn retry(key: &str, value: Value) -> Result<Retry> {
    let mut retry = Retry::default();
    for (name, value) in table(key, value)? {
        let path = join(key, &name);
        match name.as_str() {
            "max_attempts" => retry.max_attempts = u32_from(&path, &value, 1)?,
            "max_total_s" => retry.max_total_s = u32_from(&path, &value, 1)?,
            "max_wait_s" => retry.max_wait_s = u32_from(&path, &value, 0)?,
            _ => return Err(unknown(&path)),
        }
    }
    Ok(retry)
}

fn compaction(key: &str, value: Value) -> Result<Compaction> {
    let mut c = Compaction::default();
    for (name, value) in table(key, value)? {
        let path = join(key, &name);
        match name.as_str() {
            "percent" => c.percent = integer(&path, &value, 1, 100)?,
            "keep_recent_tokens" => c.keep_recent_tokens = u64_from(&path, &value, 0)?,
            "keep_user_tokens" => c.keep_user_tokens = u64_from(&path, &value, 0)?,
            "keep_tool_results" => c.keep_tool_results = u32_from(&path, &value, 0)?,
            _ => return Err(unknown(&path)),
        }
    }
    Ok(c)
}

fn update(key: &str, value: Value) -> Result<Update> {
    let mut update = Update::default();
    for (name, value) in table(key, value)? {
        let path = join(key, &name);
        match name.as_str() {
            "url" => update.url = Some(string(&path, value)?),
            "allow_http" => update.allow_http = boolean(&path, value)?,
            "public_key" => update.public_key = Some(string(&path, value)?),
            _ => return Err(unknown(&path)),
        }
    }
    Ok(update)
}

fn providers(key: &str, value: Value) -> Result<BTreeMap<String, Profile>> {
    table(key, value)?
        .into_iter()
        .map(|(name, value)| {
            let path = join(key, &name);
            if !check::is_profile_name(&name) {
                return Err(invalid(
                    &path,
                    "a profile name is 1 to 64 of a-z, 0-9, _ and -",
                ));
            }
            if name == "inline" {
                return Err(invalid(
                    &path,
                    "inline names providers given in a request and cannot name a profile",
                ));
            }
            Ok((name, profile(&path, value)?))
        })
        .collect()
}

fn profile(key: &str, value: Value) -> Result<Profile> {
    let mut dialect = None;
    let mut base_url = None;
    let mut allow_http = false;
    let mut sources = Vec::new();
    let mut auth = None;
    let mut extra_headers = BTreeMap::new();
    let mut default_model = None;
    let mut caps = None;
    let mut models = BTreeMap::new();
    for (name, value) in table(key, value)? {
        let path = join(key, &name);
        match name.as_str() {
            "dialect" => dialect = Some(variant(&path, value)?),
            "base_url" => base_url = Some(string(&path, value)?),
            "allow_http" => allow_http = boolean(&path, value)?,
            "api_key" => sources.push(KeySource::Literal(Secret::new(string(&path, value)?))),
            "api_key_env" => sources.push(KeySource::Env(string(&path, value)?)),
            "api_key_file" => sources.push(KeySource::File(absolute_path(&path, value)?)),
            "auth" => auth = Some(variant(&path, value)?),
            "headers" => extra_headers = headers(&path, value)?,
            "default_model" => default_model = Some(string(&path, value)?),
            "capabilities" => caps = Some(capabilities(&path, value)?),
            "models" => {
                for (glob, value) in table(&path, value)? {
                    let model = capabilities(&join(&path, &glob), value)?;
                    models.insert(glob, model);
                }
            }
            _ => return Err(unknown(&path)),
        }
    }
    let dialect = dialect.ok_or_else(|| invalid(key, "dialect is required"))?;
    let base_url = base_url.ok_or_else(|| invalid(key, "base_url is required"))?;
    check::check_http_url(&base_url, allow_http)
        .map_err(|e| invalid(&join(key, "base_url"), e.to_string()))?;
    if sources.len() > 1 {
        return Err(invalid(
            key,
            "set at most one of api_key, api_key_env and api_key_file",
        ));
    }
    Ok(Profile {
        dialect,
        base_url,
        allow_http,
        key: sources.pop(),
        auth,
        headers: extra_headers,
        default_model,
        capabilities: caps,
        models,
    })
}

/// Reads a capability map. Field names come from [`Capabilities`] itself,
/// and each field is decoded alone so an error names its key.
fn capabilities(key: &str, value: Value) -> Result<Capabilities> {
    let table = table(key, value)?;
    let fields = capability_fields();
    for (name, value) in &table {
        let path = join(key, name);
        if !fields.contains(&name.as_str()) {
            return Err(unknown(&path));
        }
        let single = Table::from_iter([(name.clone(), value.clone())]);
        Capabilities::deserialize(single).map_err(|e| invalid(&path, e.message()))?;
    }
    Capabilities::deserialize(table).map_err(|e| invalid(key, e.message()))
}

fn headers(key: &str, value: Value) -> Result<BTreeMap<String, String>> {
    let headers: BTreeMap<String, String> = table(key, value)?
        .into_iter()
        .map(|(name, value)| {
            let value = string(&join(key, &name), value)?;
            Ok((name, value))
        })
        .collect::<Result<_>>()?;
    check::check_headers(&headers).map_err(|(name, e)| invalid(&join(key, name), e.to_string()))?;
    Ok(headers)
}

fn kind(value: &Value) -> &'static str {
    match value {
        Value::String(_) => "a string",
        Value::Integer(_) => "an integer",
        Value::Float(_) => "a float",
        Value::Boolean(_) => "a boolean",
        Value::Datetime(_) => "a datetime",
        Value::Array(_) => "an array",
        Value::Table(_) => "a table",
    }
}

fn expected(key: &str, what: &str, found: &Value) -> Invalid {
    invalid(key, format!("expected {what}, found {}", kind(found)))
}

fn table(key: &str, value: Value) -> Result<Table> {
    match value {
        Value::Table(table) => Ok(table),
        other => Err(expected(key, "a table", &other)),
    }
}

fn string(key: &str, value: Value) -> Result<String> {
    match value {
        Value::String(s) => Ok(s),
        other => Err(expected(key, "a string", &other)),
    }
}

fn boolean(key: &str, value: Value) -> Result<bool> {
    match value {
        Value::Boolean(b) => Ok(b),
        other => Err(expected(key, "a boolean", &other)),
    }
}

/// An absolute path; `~` is not expanded.
fn absolute_path(key: &str, value: Value) -> Result<PathBuf> {
    let path = PathBuf::from(string(key, value)?);
    if path.is_absolute() {
        Ok(path)
    } else {
        Err(invalid(key, "must be an absolute path"))
    }
}

fn socket_addr(key: &str, value: Value) -> Result<SocketAddr> {
    string(key, value)?
        .parse()
        .map_err(|_| invalid(key, SOCKET_ADDR_EXPECTED))
}

fn cache_ttl(key: &str, value: Value) -> Result<CacheTtl> {
    match string(key, value)?.as_str() {
        "5m" => Ok(CacheTtl::FiveMinutes),
        "1h" => Ok(CacheTtl::OneHour),
        _ => Err(invalid(key, "expected \"5m\" or \"1h\"")),
    }
}

fn variant<T: DeserializeOwned>(key: &str, value: Value) -> Result<T> {
    T::deserialize(value).map_err(|e| invalid(key, e.message()))
}

fn u32_from(key: &str, value: &Value, min: u32) -> Result<u32> {
    integer(key, value, min.into(), u32::MAX.into())
}

fn u64_from(key: &str, value: &Value, min: u64) -> Result<u64> {
    integer(key, value, min, MAX_SAFE_INTEGER)
}

/// A TOML integer in `min..=max`; a float is a type error.
fn integer<T: TryFrom<u64>>(key: &str, value: &Value, min: u64, max: u64) -> Result<T> {
    let Value::Integer(n) = value else {
        return Err(expected(key, "an integer", value));
    };
    u64::try_from(*n)
        .ok()
        .filter(|n| (min..=max).contains(n))
        .and_then(|n| T::try_from(n).ok())
        .ok_or_else(|| invalid(key, format!("{n} is out of range ({min} to {max})")))
}

/// The field names the derived `Deserialize` of [`Capabilities`] accepts.
fn capability_fields() -> &'static [&'static str] {
    struct Probe<'a>(&'a mut &'static [&'static str]);

    impl<'de> Deserializer<'de> for Probe<'_> {
        type Error = de::value::Error;

        fn deserialize_any<V: Visitor<'de>>(
            self,
            _: V,
        ) -> std::result::Result<V::Value, Self::Error> {
            Err(de::Error::custom("not a struct"))
        }

        fn deserialize_struct<V: Visitor<'de>>(
            self,
            _: &'static str,
            fields: &'static [&'static str],
            _: V,
        ) -> std::result::Result<V::Value, Self::Error> {
            *self.0 = fields;
            Err(de::Error::custom("fields read"))
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes
            byte_buf option unit unit_struct newtype_struct seq tuple tuple_struct map
            enum identifier ignored_any
        }
    }

    let mut fields: &'static [&'static str] = &[];
    let _ = Capabilities::deserialize(Probe(&mut fields));
    fields
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_retention_accepts_zero_and_defaults_to_twenty_thousand_tokens() {
        let read =
            |s: &str| config(s.parse().expect("table")).map(|c| c.live.compaction.keep_user_tokens);
        assert_eq!(read("").expect("default"), 20_000);
        assert_eq!(
            read("compaction.keep_user_tokens = 0").expect("disabled"),
            0
        );
        assert_eq!(
            read("compaction.keep_user_tokens = 125").expect("custom"),
            125
        );
        assert!(read("compaction.keep_user_tokens = -1").is_err());
    }

    #[test]
    fn capability_fields_come_from_the_type() {
        assert!(capability_fields().contains(&"silent_truncation"));
    }

    #[test]
    fn paths_quote_keys_that_are_not_bare() {
        assert_eq!(join("", "limits"), "limits");
        assert_eq!(
            join("providers.a.models", "deepseek-*"),
            r#"providers.a.models."deepseek-*""#
        );
    }
}
