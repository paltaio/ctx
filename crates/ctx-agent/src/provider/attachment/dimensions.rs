//! The width and height of a stored image, read from its header: PNG
//! `IHDR`, the GIF logical screen descriptor, the first JPEG start-of-frame
//! segment, and the WebP `VP8 `, `VP8L` or `VP8X` chunk. Only the bytes the
//! header needs are read.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::input::sniff_image;

/// Bytes read before the format is known; enough for every header but
/// JPEG's.
const HEAD: usize = 30;
/// Read buffer for walking JPEG segments.
const BUFFER: usize = 1024;

/// Width and height in pixels of the PNG, GIF, JPEG or WebP image at
/// `path`. `None` for another format, or a header cut short or malformed.
pub(super) fn dimensions(path: &Path) -> Option<(u32, u32)> {
    let mut reader = BufReader::with_capacity(BUFFER, File::open(path).ok()?);
    let mut head = Vec::with_capacity(HEAD);
    reader
        .by_ref()
        .take(HEAD as u64)
        .read_to_end(&mut head)
        .ok()?;
    let (media_type, _) = sniff_image(&head)?;
    match media_type {
        "image/png" => png(&head),
        "image/gif" => gif(&head),
        "image/jpeg" => {
            reader.seek(SeekFrom::Start(2)).ok()?;
            jpeg(&mut reader)
        }
        "image/webp" => webp(&head),
        _ => None,
    }
}

fn png(head: &[u8]) -> Option<(u32, u32)> {
    if head.get(12..16)? != b"IHDR" {
        return None;
    }
    Some((be(head.get(16..20)?), be(head.get(20..24)?)))
}

fn gif(head: &[u8]) -> Option<(u32, u32)> {
    Some((le(head.get(6..8)?), le(head.get(8..10)?)))
}

fn webp(head: &[u8]) -> Option<(u32, u32)> {
    match head.get(12..16)? {
        b"VP8 " => {
            if head.get(23..26)? != [0x9D, 0x01, 0x2A] {
                return None;
            }
            Some((
                le(head.get(26..28)?) & 0x3FFF,
                le(head.get(28..30)?) & 0x3FFF,
            ))
        }
        b"VP8L" => {
            if *head.get(20)? != 0x2F {
                return None;
            }
            let bits = le(head.get(21..25)?);
            Some(((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1))
        }
        b"VP8X" => Some((le(head.get(24..27)?) + 1, le(head.get(27..30)?) + 1)),
        _ => None,
    }
}

/// Walks the segments after the start-of-image marker to the first
/// start-of-frame segment, skipping the others by their length.
fn jpeg(reader: &mut BufReader<File>) -> Option<(u32, u32)> {
    loop {
        if byte(reader)? != 0xFF {
            return None;
        }
        let mut marker = byte(reader)?;
        while marker == 0xFF {
            marker = byte(reader)?;
        }
        match marker {
            // Markers with no segment.
            0x01 | 0xD0..=0xD8 => {}
            // End of image, or scan data before any frame header.
            0xD9 | 0xDA => return None,
            0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
                let mut frame = [0; 7];
                reader.read_exact(&mut frame).ok()?;
                return Some((be(&frame[5..7]), be(&frame[3..5])));
            }
            _ => {
                let mut length = [0; 2];
                reader.read_exact(&mut length).ok()?;
                let skip = i64::from(be(&length).checked_sub(2)?);
                reader.seek_relative(skip).ok()?;
            }
        }
    }
}

fn byte(reader: &mut impl Read) -> Option<u8> {
    let mut byte = [0];
    reader.read_exact(&mut byte).ok()?;
    Some(byte[0])
}

/// A big-endian integer of up to 4 bytes.
fn be(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0, |n, &b| (n << 8) | u32::from(b))
}

/// A little-endian integer of up to 4 bytes.
fn le(bytes: &[u8]) -> u32 {
    bytes.iter().rev().fold(0, |n, &b| (n << 8) | u32::from(b))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";

    fn read(bytes: &[u8]) -> Option<(u32, u32)> {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("image");
        fs::write(&path, bytes).expect("image");
        dimensions(&path)
    }

    #[test]
    fn png_and_gif_headers() {
        let mut png = PNG.to_vec();
        png.extend([0, 0, 0, 13]);
        png.extend(b"IHDR");
        png.extend(9000_u32.to_be_bytes());
        png.extend(200_u32.to_be_bytes());
        png.extend([8, 6, 0, 0, 0]);
        assert_eq!(read(&png), Some((9000, 200)));
        let mut gif = b"GIF89a".to_vec();
        gif.extend(640_u16.to_le_bytes());
        gif.extend(480_u16.to_le_bytes());
        gif.extend([0, 0, 0]);
        assert_eq!(read(&gif), Some((640, 480)));
    }

    #[test]
    fn webp_headers() {
        let riff = |chunk: &[u8; 4], data: &[u8]| {
            let mut bytes = b"RIFF\0\0\0\0WEBP".to_vec();
            bytes.extend(chunk);
            bytes.extend(u32::try_from(data.len()).expect("small").to_le_bytes());
            bytes.extend(data);
            bytes
        };
        let mut lossy = vec![0, 0, 0, 0x9D, 0x01, 0x2A];
        lossy.extend(8001_u16.to_le_bytes());
        lossy.extend(300_u16.to_le_bytes());
        assert_eq!(read(&riff(b"VP8 ", &lossy)), Some((8001, 300)));
        // Width and height, each stored less one in 14 bits.
        let (width, height): (u32, u32) = (400, 9000);
        let bits = (width - 1) | ((height - 1) << 14);
        let mut lossless = vec![0x2F];
        lossless.extend(bits.to_le_bytes());
        assert_eq!(read(&riff(b"VP8L", &lossless)), Some((400, 9000)));
        let mut extended = vec![0, 0, 0, 0];
        extended.extend(&16_383_u32.to_le_bytes()[..3]);
        extended.extend(&99_u32.to_le_bytes()[..3]);
        assert_eq!(read(&riff(b"VP8X", &extended)), Some((16_384, 100)));
    }

    #[test]
    fn a_jpeg_frame_after_a_large_app1_segment_is_read() {
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE1];
        jpeg.extend(65_535_u16.to_be_bytes());
        jpeg.extend(vec![0xFF; 65_533]);
        jpeg.extend([0xFF, 0xC4, 0, 4, 0, 0]);
        jpeg.extend([0xFF, 0xFF, 0xC2, 0, 17, 8]);
        jpeg.extend(1080_u16.to_be_bytes());
        jpeg.extend(8200_u16.to_be_bytes());
        jpeg.extend([3, 1, 0x22, 0]);
        assert_eq!(read(&jpeg), Some((8200, 1080)));
    }

    #[test]
    fn short_or_unknown_headers_have_no_dimensions() {
        let mut png = PNG.to_vec();
        png.extend([0, 0, 0, 13]);
        png.extend(b"IHDR");
        png.extend([0, 0]);
        assert_eq!(read(&png), None);
        assert_eq!(read(b"GIF89a\x10"), None);
        assert_eq!(read(&[0xFF, 0xD8, 0xFF, 0xE0, 0, 16, 0]), None);
        assert_eq!(read(&[0xFF, 0xD8, 0xFF, 0xDA, 0, 8]), None);
        assert_eq!(read(&[0xFF, 0xD8, 0xFF, 0xE0, 0, 1, 0xFF, 0xC0]), None);
        assert_eq!(read(&[0xFF, 0xD8, 0xFF, 0xE0, 0, 0, 0xFF, 0xC0]), None);
        assert_eq!(read(b"RIFF\0\0\0\0WEBPVP8 "), None);
        assert_eq!(read(b"BM"), None);
        assert_eq!(read(b""), None);
    }
}
