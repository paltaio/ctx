//! What a request sends for an image or file part: the bytes for the
//! dialect's native block, or the text that stands for the part.
//!
//! A request sends at most [`MAX_NATIVE`] images and PDFs as native
//! blocks, [`MAX_NATIVE_BYTES`] in all, user items and tool results alike.
//! The newest ones stay native; the first one, counting back from the end,
//! that would break either bound and every one before it are sent as a
//! note with the stored file's path. An image above [`MAX_IMAGE_BYTES`] or
//! [`MAX_IMAGE_SIDE`] pixels on a side is never sent as a block and takes
//! no place in those bounds; it is sent as a note too.

mod dimensions;

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use self::dimensions::dimensions;
use super::capability::CapabilitySet;
use super::message::Message;
use crate::log;
use crate::protocol::Dialect;
use crate::store::StoredPart;

pub(crate) const PDF: &str = "application/pdf";
/// Text files up to this size are sent inline.
const INLINE_FILE_BYTES: usize = 256 << 10;
/// Native image and PDF blocks one request sends at most.
const MAX_NATIVE: usize = 20;
/// Decoded bytes of the native blocks of one request at most.
const MAX_NATIVE_BYTES: u64 = 16 << 20;
/// A PDF is sent as a PDF only when its bytes start with this.
const PDF_MAGIC: &[u8; 5] = b"%PDF-";
/// Decoded bytes of one native image at most: 5,242,880 bytes in base64.
const MAX_IMAGE_BYTES: u64 = 3_932_160;
/// Width and height of one native image at most, in pixels.
const MAX_IMAGE_SIDE: u32 = 8000;

/// How a request sends an attachment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Rendered {
    /// The file's bytes, for the dialect's native block.
    Native(Vec<u8>),
    Text(String),
}

/// The attachments of one request: which go out as native blocks and
/// what the others are sent as.
#[derive(Debug)]
pub(crate) struct Attachments<'a> {
    /// The session directory the stored paths are relative to.
    dir: &'a Path,
    image_input: bool,
    pdf_input: bool,
    /// The dialect has a PDF block.
    pdf_block: bool,
    /// Files sent as native blocks.
    native: HashSet<&'a str>,
    /// Files that would be native blocks but are past the request's
    /// bounds, with their sizes.
    left_out: HashMap<&'a str, u64>,
    /// Images the model can view that are too large for one block.
    too_large: HashMap<&'a str, Oversize>,
}

/// An image above the size or the dimensions one block takes.
#[derive(Debug)]
struct Oversize {
    bytes: u64,
    /// Width and height in pixels, when the header could be read.
    dimensions: Option<(u32, u32)>,
}

impl<'a> Attachments<'a> {
    /// The attachments of a request in `dialect` that sends `messages`, on
    /// a model with `caps`.
    pub(crate) fn new(
        messages: &'a [Message],
        dir: &'a Path,
        caps: &CapabilitySet,
        dialect: Dialect,
    ) -> Self {
        let mut attachments = Self {
            dir,
            image_input: caps.image_input,
            pdf_input: caps.pdf_input,
            pdf_block: dialect != Dialect::Chat,
            native: HashSet::new(),
            left_out: HashMap::new(),
            too_large: HashMap::new(),
        };
        let candidates: Vec<(&'a str, u64)> = messages
            .iter()
            .flat_map(|message| match message {
                Message::User(parts) => parts.as_slice(),
                Message::ToolResult(result) => result.content.as_slice(),
                Message::Assistant(_) => &[],
            })
            .filter_map(|part| attachments.candidate(part))
            .collect();
        let mut first_native = candidates.len();
        let mut total = 0u64;
        for (index, &(_, size)) in candidates.iter().enumerate().rev() {
            let count = candidates.len() - index;
            total = total.saturating_add(size);
            if count > MAX_NATIVE || total > MAX_NATIVE_BYTES {
                break;
            }
            first_native = index;
        }
        let (left_out, native) = candidates.split_at(first_native);
        attachments.left_out = left_out.iter().copied().collect();
        attachments.native = native.iter().map(|&(file, _)| file).collect();
        attachments
    }

    /// The file and size of a part this request would send as a native
    /// block, budget aside: an image the model can view that fits one
    /// block, or a PDF the model and the dialect take whose bytes start
    /// like one. An image too large for a block is kept in `too_large`.
    fn candidate(&mut self, part: &'a StoredPart) -> Option<(&'a str, u64)> {
        match part {
            StoredPart::Image { file, .. } if self.image_input => {
                let path = self.dir.join(file);
                let bytes = fs::metadata(&path).ok()?.len();
                let dimensions = dimensions(&path);
                let over_side_limit = dimensions.is_some_and(|(w, h)| w.max(h) > MAX_IMAGE_SIDE);
                if bytes > MAX_IMAGE_BYTES || over_side_limit {
                    self.too_large.insert(file, Oversize { bytes, dimensions });
                    return None;
                }
                Some((file, bytes))
            }
            StoredPart::File {
                media_type, file, ..
            } if media_type == PDF && self.pdf_input && self.pdf_block => {
                pdf_bytes(&self.dir.join(file)).map(|size| (file.as_str(), size))
            }
            StoredPart::Text { .. } | StoredPart::Image { .. } | StoredPart::File { .. } => None,
        }
    }

    /// An image part stored at `file`.
    pub(crate) fn image(&self, media_type: &str, file: &str) -> Rendered {
        let path = self.dir.join(file);
        if let Some(image) = self.too_large.get(file) {
            let px = image
                .dimensions
                .map(|(w, h)| format!(", {w}x{h} px"))
                .unwrap_or_default();
            return Rendered::Text(format!(
                "[image attached: {} ({media_type}, {} bytes{px}); too large to send: the limit is \
                 {MAX_IMAGE_SIDE} px per side and {MAX_IMAGE_BYTES} bytes]",
                path.display(),
                image.bytes
            ));
        }
        if let Some(size) = self.left_out.get(file) {
            return Rendered::Text(format!(
                "[image attached: {} ({media_type}, {size} bytes); not included in this request]",
                path.display()
            ));
        }
        if self.native.contains(file) {
            return match read(&path) {
                Some(bytes) => Rendered::Native(bytes),
                None => Rendered::Text(unreadable("image", media_type, &path)),
            };
        }
        match size(&path) {
            Some(size) if !self.image_input => Rendered::Text(format!(
                "[image attached: {} ({media_type}, {size} bytes); the current model cannot view \
                 images]",
                path.display()
            )),
            _ => Rendered::Text(unreadable("image", media_type, &path)),
        }
    }

    /// A file part named `name` stored at `file`: a PDF block, or the text
    /// of [`Attachments::file_text`].
    pub(crate) fn file(&self, name: &str, media_type: &str, file: &str) -> Rendered {
        if self.native.contains(file) {
            let path = self.dir.join(file);
            return match read(&path) {
                Some(bytes) => Rendered::Native(bytes),
                None => Rendered::Text(unreadable("file", media_type, &path)),
            };
        }
        Rendered::Text(self.file_text(name, media_type, file))
    }

    /// A file part as text: the content of a small UTF-8 file, else a note
    /// with its path. On a dialect without a PDF block, a PDF the model
    /// takes is always the note.
    pub(crate) fn file_text(&self, name: &str, media_type: &str, file: &str) -> String {
        let path = self.dir.join(file);
        if let Some(&size) = self.left_out.get(file) {
            return file_note(media_type, &path, size);
        }
        if media_type == PDF && self.pdf_input && !self.pdf_block {
            return match size(&path) {
                Some(size) => file_note(media_type, &path, size),
                None => unreadable("file", media_type, &path),
            };
        }
        let Some(bytes) = read(&path) else {
            return unreadable("file", media_type, &path);
        };
        if bytes.len() <= INLINE_FILE_BYTES
            && let Ok(text) = std::str::from_utf8(&bytes)
        {
            return format!(
                "<file name=\"{name}\" path=\"{}\">\n{text}\n</file>",
                path.display()
            );
        }
        file_note(media_type, &path, bytes.len() as u64)
    }
}

/// The size of the file at `path` when a request sends it as inline text:
/// valid UTF-8 and at most [`INLINE_FILE_BYTES`].
pub(crate) fn inline_text_bytes(path: &Path) -> Option<u64> {
    let size = fs::metadata(path).ok()?.len();
    if size > INLINE_FILE_BYTES as u64 {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    std::str::from_utf8(&bytes).ok().map(|_| size)
}

/// The size of the file at `path` when its bytes start like a PDF.
pub(crate) fn pdf_bytes(path: &Path) -> Option<u64> {
    let mut opened = File::open(path).ok()?;
    let mut magic = [0; PDF_MAGIC.len()];
    opened.read_exact(&mut magic).ok()?;
    if &magic != PDF_MAGIC {
        return None;
    }
    Some(opened.metadata().ok()?.len())
}

/// An attachment's bytes; a file that cannot be read is logged.
fn read(path: &Path) -> Option<Vec<u8>> {
    fs::read(path)
        .inspect_err(|e| log::warn(format_args!("cannot read {}: {e}", path.display())))
        .ok()
}

/// An attachment's size; a file that cannot be read is logged.
fn size(path: &Path) -> Option<u64> {
    fs::metadata(path)
        .inspect_err(|e| log::warn(format_args!("cannot read {}: {e}", path.display())))
        .ok()
        .map(|meta| meta.len())
}

/// A file that is not sent inline; tools can open it at its path.
fn file_note(media_type: &str, path: &Path, size: u64) -> String {
    format!(
        "[file attached: {} ({media_type}, {size} bytes)]",
        path.display()
    )
}

/// An attachment whose stored file cannot be read; `kind` is `image` or
/// `file`.
fn unreadable(kind: &str, media_type: &str, path: &Path) -> String {
    format!(
        "[{kind} attached: {} ({media_type}); the file cannot be read]",
        path.display()
    )
}

#[cfg(test)]
mod tests;
