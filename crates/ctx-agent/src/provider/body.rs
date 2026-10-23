//! Request bodies written into one buffer from the messages they send, as
//! borrowed views that serialize in place. Objects write their keys in
//! sorted order.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;

use serde::Serialize;
use serde::ser::{SerializeMap, Serializer};
use serde_json::{Map, Value};

use super::attachment::{Attachments, Rendered};
use crate::base64;
use crate::store::StoredPart;

/// `body` as compact JSON.
pub(super) fn to_vec(body: &impl Serialize) -> Vec<u8> {
    serde_json::to_vec(body).expect("a request body has string keys and goes into memory")
}

/// A JSON array of what `F` yields, made each time it is written.
pub(super) struct Array<F>(pub(super) F);

impl<F, I> Serialize for Array<F>
where
    F: Fn() -> I,
    I: IntoIterator,
    I::Item: Serialize,
{
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq((self.0)())
    }
}

/// A JSON string that `F` writes in pieces.
pub(super) struct Pieces<F>(pub(super) F);

impl<F> Serialize for Pieces<F>
where
    F: Fn(&mut fmt::Formatter<'_>) -> fmt::Result,
{
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&fmt::from_fn(&self.0))
    }
}

/// `prefix`, then `text`, as one JSON string.
pub(super) struct Prefixed<'a> {
    pub(super) prefix: &'static str,
    pub(super) text: &'a str,
}

impl Serialize for Prefixed<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.prefix.is_empty() {
            return serializer.serialize_str(self.text);
        }
        Pieces(|f: &mut fmt::Formatter<'_>| {
            f.write_str(self.prefix)?;
            f.write_str(self.text)
        })
        .serialize(serializer)
    }
}

/// A `data:` URL of base64 bytes.
pub(super) struct DataUrl<'a> {
    pub(super) media_type: &'a str,
    pub(super) base64: &'a str,
}

impl Serialize for DataUrl<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Pieces(|f: &mut fmt::Formatter<'_>| {
            f.write_str("data:")?;
            f.write_str(self.media_type)?;
            f.write_str(";base64,")?;
            f.write_str(self.base64)
        })
        .serialize(serializer)
    }
}

/// The entries of `map` with `key` set to `value`, in key order.
pub(super) struct With<'a, T> {
    pub(super) map: &'a Map<String, Value>,
    pub(super) key: &'a str,
    pub(super) value: T,
}

impl<T: Serialize> Serialize for With<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut object = serializer.serialize_map(None)?;
        let mut pending = Some(&self.value);
        for (name, value) in self.map {
            match name.as_str().cmp(self.key) {
                Ordering::Less => object.serialize_entry(name, value)?,
                Ordering::Equal => {}
                Ordering::Greater => {
                    if let Some(set) = pending.take() {
                        object.serialize_entry(self.key, set)?;
                    }
                    object.serialize_entry(name, value)?;
                }
            }
        }
        if let Some(set) = pending {
            object.serialize_entry(self.key, set)?;
        }
        object.end()
    }
}

/// The `{"type": "ephemeral"}` cache breakpoint.
#[derive(Clone, Copy, Serialize)]
pub(super) struct Ephemeral {
    r#type: &'static str,
}

pub(super) const EPHEMERAL: Ephemeral = Ephemeral {
    r#type: "ephemeral",
};

/// An attachment as the dialect's native block, its bytes in base64, or
/// the text that stands for it.
pub(super) enum Attachment<'a> {
    Image {
        media_type: &'a str,
        data: String,
    },
    File {
        name: &'a str,
        media_type: &'a str,
        data: String,
    },
    Text(Cow<'a, str>),
}

impl<'a> Attachment<'a> {
    /// `part` rendered by `attachments`.
    pub(super) fn of(part: &'a StoredPart, attachments: &Attachments<'_>) -> Self {
        match part {
            StoredPart::Image { media_type, file } => match attachments.image(media_type, file) {
                Rendered::Native(bytes) => Self::Image {
                    media_type,
                    data: base64::encode(&bytes),
                },
                Rendered::Text(text) => Self::Text(text.into()),
            },
            StoredPart::File {
                name,
                media_type,
                file,
            } => match attachments.file(name, media_type, file) {
                Rendered::Native(bytes) => Self::File {
                    name,
                    media_type,
                    data: base64::encode(&bytes),
                },
                Rendered::Text(text) => Self::Text(text.into()),
            },
            StoredPart::Text { text } => Self::Text(text.into()),
        }
    }
}

/// `body` as a JSON value.
#[cfg(test)]
pub(super) fn to_value(body: &impl Serialize) -> Value {
    serde_json::from_slice(&to_vec(body)).expect("a body is JSON")
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_key_goes_in_at_its_place_in_key_order_and_replaces_its_entry() {
        let map = json!({"a": 1, "m": 2, "z": 3});
        let map = map.as_object().expect("an object");
        let with = |key| String::from_utf8(to_vec(&With { map, key, value: 0 })).expect("UTF-8");
        assert_eq!(with("0"), r#"{"0":0,"a":1,"m":2,"z":3}"#);
        assert_eq!(with("b"), r#"{"a":1,"b":0,"m":2,"z":3}"#);
        assert_eq!(with("m"), r#"{"a":1,"m":0,"z":3}"#);
        assert_eq!(with("zz"), r#"{"a":1,"m":2,"z":3,"zz":0}"#);
        let empty = Map::new();
        let only = With {
            map: &empty,
            key: "k",
            value: "v",
        };
        assert_eq!(to_vec(&only), br#"{"k":"v"}"#);
    }

    #[test]
    fn strings_written_in_pieces_are_escaped_like_whole_ones() {
        let text = "a \"quoted\"\n\u{1}\u{e9} line\\";
        let whole = to_vec(&format!("Error: {text}"));
        assert_eq!(
            to_vec(&Prefixed {
                prefix: "Error: ",
                text
            }),
            whole
        );
        assert_eq!(to_vec(&Prefixed { prefix: "", text }), to_vec(&text));
        let url = DataUrl {
            media_type: "image/png",
            base64: "iVBORw==",
        };
        assert_eq!(to_vec(&url), br#""data:image/png;base64,iVBORw==""#);
    }
}
