//! Field readers: `null` reads as absent, request integers stay within
//! what a JSON number carries exactly, and request efforts must be known.

use serde::de::{self, Deserialize, Deserializer};

use super::request::Effort;

/// 2^53 - 1, the largest integer a JSON number carries exactly.
pub(crate) const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

pub(super) fn or_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Option::<T>::deserialize(deserializer).map(Option::unwrap_or_default)
}

pub(super) fn or_true<'de, D: Deserializer<'de>>(deserializer: D) -> Result<bool, D::Error> {
    Option::<bool>::deserialize(deserializer).map(|v| v.unwrap_or(true))
}

pub(super) fn safe_u64<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<u64>, D::Error> {
    match Option::<u64>::deserialize(deserializer)? {
        Some(v) if v > MAX_SAFE_INTEGER => {
            Err(de::Error::custom(format_args!("{v} is above 2^53 - 1")))
        }
        v => Ok(v),
    }
}

pub(super) fn positive_safe_u64<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<u64>, D::Error> {
    match safe_u64(deserializer)? {
        Some(0) => Err(de::Error::custom("0 is below 1")),
        v => Ok(v),
    }
}

pub(super) fn safe_u64_or_zero<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<u64, D::Error> {
    safe_u64(deserializer).map(Option::unwrap_or_default)
}

pub(super) fn known_effort<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Effort>, D::Error> {
    match Option::<Effort>::deserialize(deserializer)? {
        Some(Effort::Unknown) => Err(unknown_effort()),
        effort => Ok(effort),
    }
}

pub(super) fn known_efforts<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<Effort>>, D::Error> {
    let efforts = Option::<Vec<Effort>>::deserialize(deserializer)?;
    if efforts.iter().flatten().any(|e| *e == Effort::Unknown) {
        return Err(unknown_effort());
    }
    Ok(efforts)
}

fn unknown_effort<E: de::Error>() -> E {
    E::custom("unknown effort; expected none, minimal, low, medium, high, xhigh or max")
}
