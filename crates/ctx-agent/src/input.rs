//! Client input content: size and type checks, base64 decoding, and the
//! names attachments get under the session's `files/` directory.

use std::fmt;

use crate::base64;
use crate::protocol::{Content, Part};
use crate::store::{Attachment, InputPart};

const MIB: usize = 1 << 20;

/// Bytes of one text part.
pub const MAX_TEXT_BYTES: usize = MIB;
/// Decoded bytes of one image or file part.
pub const MAX_ATTACHMENT_BYTES: usize = 4 * MIB;
/// Text bytes plus decoded attachment bytes of one input.
pub const MAX_INPUT_BYTES: usize = 6 * MIB;
/// Bytes of a file part's name.
pub const MAX_NAME_BYTES: usize = 255;

/// Image media types accepted, each with the extension of its file name.
const IMAGE_TYPES: [(&str, &str); 4] = [
    ("image/png", "png"),
    ("image/jpeg", "jpeg"),
    ("image/gif", "gif"),
    ("image/webp", "webp"),
];

/// Checks an input and decodes its attachments. A plain string is one text
/// part. Each attachment is numbered by its 1-based place in the content
/// and named after the file part's name without `/`, `\` and NUL, or
/// `image.<type>` for an image. The writer cuts a long name to fit its
/// file name.
pub fn decode(content: Content) -> Result<Vec<InputPart>, InputError> {
    let parts = match content {
        Content::Text(text) => vec![Part::Text { text }],
        Content::Parts(parts) => parts,
    };
    if parts.is_empty() {
        return Err(InputError::Empty);
    }
    let mut checked = Vec::with_capacity(parts.len());
    let mut total = 0usize;
    for (index, part) in parts.into_iter().enumerate() {
        let at = |kind| part_error(index, kind);
        let (bytes, part) = match part {
            Part::Text { text } if text.len() > MAX_TEXT_BYTES => {
                return Err(at(PartError::TextTooLarge { bytes: text.len() }));
            }
            Part::Text { text } => (text.len(), Checked::Text(text)),
            Part::Image { media_type, data } => {
                let Some((media_type, extension)) = image_type(&media_type) else {
                    return Err(at(PartError::ImageType { media_type }));
                };
                let bytes = attachment_len(&data).map_err(at)?;
                let image = Checked::Image {
                    media_type,
                    extension,
                    data,
                };
                (bytes, image)
            }
            Part::File {
                name,
                media_type,
                data,
            } => {
                if name.len() > MAX_NAME_BYTES {
                    return Err(at(PartError::NameTooLong { bytes: name.len() }));
                }
                let bytes = attachment_len(&data).map_err(at)?;
                let file = Checked::File {
                    name: clean_name(&name),
                    media_type,
                    data,
                };
                (bytes, file)
            }
        };
        total = total.saturating_add(bytes);
        if total > MAX_INPUT_BYTES {
            return Err(InputError::TooLarge);
        }
        checked.push(part);
    }
    checked
        .into_iter()
        .enumerate()
        .map(|(index, part)| -> Result<InputPart, InputError> {
            let n = u32::try_from(index + 1).unwrap_or(u32::MAX);
            let bytes = |data: &str| {
                base64::decode(data).ok_or_else(|| part_error(index, PartError::Base64))
            };
            Ok(match part {
                Checked::Text(text) => InputPart::Text(text),
                Checked::Image {
                    media_type,
                    extension,
                    data,
                } => InputPart::Image {
                    media_type: media_type.to_owned(),
                    file: Attachment {
                        n,
                        name: format!("image.{extension}"),
                        data: bytes(&data)?,
                    },
                },
                Checked::File {
                    name,
                    media_type,
                    data,
                } => InputPart::File {
                    file: Attachment {
                        n,
                        name: name.clone(),
                        data: bytes(&data)?,
                    },
                    name,
                    media_type,
                },
            })
        })
        .collect()
}

/// A part whose type and size passed, its attachment still in base64.
enum Checked {
    Text(String),
    Image {
        media_type: &'static str,
        extension: &'static str,
        data: String,
    },
    File {
        name: String,
        media_type: String,
        data: String,
    },
}

fn part_error(index: usize, kind: PartError) -> InputError {
    InputError::Part {
        part: index + 1,
        kind,
    }
}

/// The canonical media type and file extension of an accepted image type,
/// compared ignoring ASCII case.
fn image_type(media_type: &str) -> Option<(&'static str, &'static str)> {
    IMAGE_TYPES
        .into_iter()
        .find(|(accepted, _)| accepted.eq_ignore_ascii_case(media_type))
}

/// The decoded size of an attachment, read from the length of its base64
/// text before anything is decoded.
fn attachment_len(data: &str) -> Result<usize, PartError> {
    let bytes = base64::decoded_len(data).ok_or(PartError::Base64)?;
    if bytes > MAX_ATTACHMENT_BYTES {
        return Err(PartError::AttachmentTooLarge { bytes });
    }
    Ok(bytes)
}

/// A file part's name without `/`, `\` and NUL; `file` when nothing is
/// left.
fn clean_name(name: &str) -> String {
    let clean: String = name
        .chars()
        .filter(|c| !matches!(c, '/' | '\\' | '\0'))
        .collect();
    if clean.is_empty() {
        "file".to_owned()
    } else {
        clean
    }
}

/// An input that is refused. The message names the part, 1-based.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputError {
    /// `content` holds no part.
    Empty,
    Part {
        part: usize,
        kind: PartError,
    },
    /// The input's text and decoded attachments together are over
    /// [`MAX_INPUT_BYTES`].
    TooLarge,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartError {
    TextTooLarge {
        bytes: usize,
    },
    ImageType {
        media_type: String,
    },
    /// `data` is not padded base64.
    Base64,
    AttachmentTooLarge {
        bytes: usize,
    },
    NameTooLong {
        bytes: usize,
    },
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("content has no parts"),
            Self::Part { part, kind } => write!(f, "content part {part}: {kind}"),
            Self::TooLarge => write!(
                f,
                "the input is over {MAX_INPUT_BYTES} bytes of text and decoded attachments"
            ),
        }
    }
}

impl fmt::Display for PartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TextTooLarge { bytes } => {
                write!(f, "text of {bytes} bytes is over {MAX_TEXT_BYTES}")
            }
            Self::ImageType { media_type } => write!(
                f,
                "image media type {media_type:?} is not image/png, image/jpeg, image/gif or \
                 image/webp"
            ),
            Self::Base64 => f.write_str("data is not padded base64"),
            Self::AttachmentTooLarge { bytes } => write!(
                f,
                "attachment of {bytes} bytes is over {MAX_ATTACHMENT_BYTES}"
            ),
            Self::NameTooLong { bytes } => {
                write!(f, "file name of {bytes} bytes is over {MAX_NAME_BYTES}")
            }
        }
    }
}

impl std::error::Error for InputError {}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    fn image(media_type: &str, data: &str) -> Part {
        Part::Image {
            media_type: media_type.into(),
            data: data.into(),
        }
    }

    fn file(name: &str, data: &str) -> Part {
        Part::File {
            name: name.into(),
            media_type: "text/plain".into(),
            data: data.into(),
        }
    }

    fn refused_part(content: Vec<Part>) -> (usize, PartError) {
        match decode(Content::Parts(content)) {
            Err(InputError::Part { part, kind }) => (part, kind),
            other => unreachable!("expected a part error, got {other:?}"),
        }
    }

    /// Base64 of `bytes` zero bytes.
    fn zeros(bytes: usize) -> String {
        assert!(bytes.is_multiple_of(3));
        "A".repeat(bytes / 3 * 4)
    }

    #[test]
    fn a_string_is_one_text_part() {
        assert_eq!(
            decode(Content::Text("hi".into())),
            Ok(vec![InputPart::Text("hi".into())])
        );
    }

    #[test]
    fn attachments_are_decoded_numbered_and_named() {
        let parts = decode(Content::Parts(vec![
            Part::Text {
                text: "look".into(),
            },
            image("IMAGE/PNG", "iVBORw=="),
            file("../notes\\today.txt", "aGk="),
        ]))
        .expect("valid input");
        assert_eq!(
            parts,
            vec![
                InputPart::Text("look".into()),
                InputPart::Image {
                    media_type: "image/png".into(),
                    file: Attachment {
                        n: 2,
                        name: "image.png".into(),
                        data: vec![0x89, 0x50, 0x4E, 0x47],
                    },
                },
                InputPart::File {
                    name: "..notestoday.txt".into(),
                    media_type: "text/plain".into(),
                    file: Attachment {
                        n: 3,
                        name: "..notestoday.txt".into(),
                        data: b"hi".to_vec(),
                    },
                },
            ]
        );
    }

    #[test]
    fn file_names_on_disk_stay_usable() {
        assert_eq!(clean_name(""), "file");
        assert_eq!(clean_name("/\\\0"), "file");
        assert_eq!(clean_name("a\0b"), "ab");
        assert_eq!(clean_name(".."), "..");
        let Ok(parts) = decode(Content::Parts(vec![file("/", "aGk="), file("..", "aGk=")])) else {
            unreachable!("names of separators or dots are accepted");
        };
        assert_matches!(
            &parts[0],
            InputPart::File { name, file, .. } if name == "file" && file.name == "file"
        );
        assert_matches!(
            &parts[1],
            InputPart::File { name, file, .. } if name == ".." && file.name == ".."
        );
        let long = "\u{e9}".repeat(127);
        let Ok(parts) = decode(Content::Parts(vec![file(&long, "aGk=")])) else {
            unreachable!("a 254-byte name is accepted");
        };
        assert_matches!(
            &parts[0],
            InputPart::File { name, file, .. } if *name == long && file.name == long
        );
    }

    #[test]
    fn parts_over_their_limits_are_refused() {
        assert_eq!(decode(Content::Parts(Vec::new())), Err(InputError::Empty));
        let text = "a".repeat(MAX_TEXT_BYTES + 1);
        assert_eq!(
            refused_part(vec![Part::Text { text: "ok".into() }, Part::Text { text }]),
            (
                2,
                PartError::TextTooLarge {
                    bytes: MAX_TEXT_BYTES + 1
                }
            )
        );
        assert_eq!(
            refused_part(vec![image("image/bmp", "aGk=")]),
            (
                1,
                PartError::ImageType {
                    media_type: "image/bmp".into()
                }
            )
        );
        assert_eq!(refused_part(vec![file("a", "aGk")]), (1, PartError::Base64));
        assert_eq!(
            refused_part(vec![image("image/png", "a!k=")]),
            (1, PartError::Base64)
        );
        let over = MAX_ATTACHMENT_BYTES + 3 - MAX_ATTACHMENT_BYTES % 3;
        assert_eq!(
            refused_part(vec![file("big", &zeros(over))]),
            (1, PartError::AttachmentTooLarge { bytes: over })
        );
        assert_eq!(
            refused_part(vec![file(&"n".repeat(MAX_NAME_BYTES + 1), "aGk=")]),
            (
                1,
                PartError::NameTooLong {
                    bytes: MAX_NAME_BYTES + 1
                }
            )
        );
        let longest = "n".repeat(MAX_NAME_BYTES);
        assert!(decode(Content::Parts(vec![file(&longest, "aGk=")])).is_ok());
    }

    #[test]
    fn the_whole_input_is_capped() {
        let half = zeros(MAX_INPUT_BYTES / 2);
        assert!(decode(Content::Parts(vec![file("a", &half), file("b", &half)])).is_ok());
        assert_eq!(
            decode(Content::Parts(vec![
                file("a", &half),
                file("b", &half),
                Part::Text {
                    text: "x".repeat(MIB)
                },
            ])),
            Err(InputError::TooLarge)
        );
    }

    #[test]
    fn errors_name_the_part() {
        assert_eq!(
            decode(Content::Parts(vec![image("image/bmp", "aGk=")]))
                .expect_err("refused")
                .to_string(),
            "content part 1: image media type \"image/bmp\" is not image/png, image/jpeg, \
             image/gif or image/webp"
        );
    }
}
