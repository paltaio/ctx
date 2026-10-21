//! The text that stands for an attachment a request does not send as a
//! native block.

use std::fs;
use std::path::Path;

use crate::log;

pub(crate) const PDF: &str = "application/pdf";
/// Text files up to this size are sent inline.
const INLINE_FILE_BYTES: usize = 256 << 10;

/// An attachment's bytes; a file that cannot be read is logged.
pub(crate) fn read(path: &Path) -> Option<Vec<u8>> {
    match fs::read(path) {
        Ok(bytes) => Some(bytes),
        Err(e) => {
            log::warn(format_args!("cannot read {}: {e}", path.display()));
            None
        }
    }
}

/// An image the model cannot view.
pub(crate) fn image_note(media_type: &str, path: &Path, size: usize) -> String {
    format!(
        "[image attached: {} ({media_type}, {size} bytes); the current model cannot view images]",
        path.display()
    )
}

/// A file that is not sent inline; tools can open it at its path.
pub(crate) fn file_note(media_type: &str, path: &Path, size: usize) -> String {
    format!(
        "[file attached: {} ({media_type}, {size} bytes)]",
        path.display()
    )
}

/// A file as text: its content when it is small UTF-8, else the note
/// with its path. `bytes` is `None` for a file that cannot be read.
pub(crate) fn file_text(name: &str, media_type: &str, path: &Path, bytes: Option<&[u8]>) -> String {
    if let Some(bytes) = bytes
        && bytes.len() <= INLINE_FILE_BYTES
        && let Ok(text) = std::str::from_utf8(bytes)
    {
        return format!(
            "<file name=\"{name}\" path=\"{}\">\n{text}\n</file>",
            path.display()
        );
    }
    file_note(media_type, path, bytes.map_or(0, <[u8]>::len))
}
