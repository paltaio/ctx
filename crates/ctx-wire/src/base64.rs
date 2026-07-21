//! Standard RFC 4648 base64 with padding, shared by every payload
//! window and bridge chunk that rides the JSONL wire.

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes bytes as standard base64 with padding.
pub fn encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b1 = chunk.get(1).copied();
        let b2 = chunk.get(2).copied();
        let group = (u32::from(chunk[0]) << 16)
            | (u32::from(b1.unwrap_or(0)) << 8)
            | u32::from(b2.unwrap_or(0));
        let sextet = |shift: u32| {
            let index = u8::try_from((group >> shift) & 63).unwrap_or(0);
            char::from(ALPHABET[usize::from(index)])
        };
        out.push(sextet(18));
        out.push(sextet(12));
        out.push(if b1.is_some() { sextet(6) } else { '=' });
        out.push(if b2.is_some() { sextet(0) } else { '=' });
    }
    out
}

/// Decodes standard base64, padded or unpadded.
///
/// # Errors
///
/// Returns an error for characters outside the alphabet, padding in the
/// middle, or a length no base64 encoding produces.
pub fn decode(data: &str) -> Result<Vec<u8>, DecodeBase64Error> {
    let trimmed = data.trim_end_matches('=');
    let padding = data.len() - trimmed.len();
    if padding > 0 && (padding > 2 || !data.len().is_multiple_of(4)) {
        return Err(DecodeBase64Error);
    }
    if trimmed.len() % 4 == 1 {
        return Err(DecodeBase64Error);
    }
    let mut out = Vec::with_capacity(trimmed.len() / 4 * 3 + 2);
    let mut group: u32 = 0;
    let mut filled = 0u32;
    for byte in trimmed.bytes() {
        let sextet = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(DecodeBase64Error),
        };
        group = (group << 6) | u32::from(sextet);
        filled += 6;
        if filled >= 8 {
            filled -= 8;
            out.push(u8::try_from((group >> filled) & 0xff).unwrap_or(0));
        }
    }
    Ok(out)
}

/// The input is not valid base64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeBase64Error;

impl std::fmt::Display for DecodeBase64Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("invalid base64")
    }
}

impl std::error::Error for DecodeBase64Error {}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use super::*;

    const VECTORS: [(&str, &str); 7] = [
        ("", ""),
        ("f", "Zg=="),
        ("fo", "Zm8="),
        ("foo", "Zm9v"),
        ("foob", "Zm9vYg=="),
        ("fooba", "Zm9vYmE="),
        ("foobar", "Zm9vYmFy"),
    ];

    #[test]
    fn encode_matches_the_rfc_4648_vectors() {
        for (input, expected) in VECTORS {
            assert_eq!(encode(input.as_bytes()), expected, "{input:?}");
        }
    }

    #[test]
    fn decode_round_trips_the_vectors() {
        for (input, encoded) in VECTORS {
            assert_eq!(decode(encoded).unwrap(), input.as_bytes(), "{encoded:?}");
        }
    }

    #[test]
    fn decode_accepts_unpadded_input() {
        assert_eq!(decode("Zm9vYg").unwrap(), b"foob");
    }

    #[test]
    fn decode_rejects_garbage() {
        for bad in ["Z", "Zm=v", "Zg=!", "%%%%", "Zg===="] {
            assert!(decode(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn binary_bytes_round_trip() {
        let bytes: Vec<u8> = (0..=255).collect();
        assert_eq!(decode(&encode(&bytes)).unwrap(), bytes);
    }
}
