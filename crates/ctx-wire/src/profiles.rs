//! The profile and account types wire payloads embed.

use std::fmt;

use serde::de::{self, IgnoredAny, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// How a profile authenticates its engine: `oauth` through credential
/// files in the mounted profile directory, `env` through the profile
/// env map alone.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileKind {
    #[default]
    Oauth,
    Env,
}

/// Who holds an account: the shared pool, or one profile holding it
/// privately. On the wire and in the registry file, `"pool"` or
/// `{"profile": "<name>"}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AccountOwner {
    Pool,
    Profile(String),
}

impl Serialize for AccountOwner {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Pool => serializer.serialize_str("pool"),
            Self::Profile(name) => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("profile", name)?;
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for AccountOwner {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct OwnerVisitor;

        impl<'de> Visitor<'de> for OwnerVisitor {
            type Value = AccountOwner;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("\"pool\" or a {profile} map")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v == "pool" {
                    Ok(AccountOwner::Pool)
                } else {
                    Err(E::invalid_value(
                        de::Unexpected::Str(v),
                        &"\"pool\" or a {profile} map",
                    ))
                }
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut profile = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "profile" {
                        profile = Some(map.next_value::<String>()?);
                    } else {
                        let _ = map.next_value::<IgnoredAny>()?;
                    }
                }
                profile
                    .map(AccountOwner::Profile)
                    .ok_or_else(|| de::Error::missing_field("profile"))
            }
        }

        deserializer.deserialize_any(OwnerVisitor)
    }
}
