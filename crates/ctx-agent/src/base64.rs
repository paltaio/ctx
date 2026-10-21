//! Standard padded base64 (RFC 4648 section 4).

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Marks a byte that is not in the alphabet.
const INVALID: u8 = 0xFF;

/// The 6-bit value of every alphabet byte, [`INVALID`] for the rest.
const VALUES: [u8; 256] = {
    let mut table = [INVALID; 256];
    let mut value: u8 = 0;
    while value < 64 {
        table[ALPHABET[value as usize] as usize] = value;
        value += 1;
    }
    table
};

pub(crate) fn encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(ALPHABET[(n >> (18 - 6 * i)) as usize & 0x3F]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// The number of bytes `text` decodes to when it has a valid length and
/// valid padding; the characters themselves are not checked.
pub(crate) fn decoded_len(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let pad = bytes.iter().rev().take_while(|&&b| b == b'=').count();
    if pad > 2 {
        return None;
    }
    Some(bytes.len() / 4 * 3 - pad)
}

/// Strict padded base64: no whitespace, padding only at the end, and zero
/// bits after the last byte.
pub(crate) fn decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(decoded_len(text)?);
    let quads = bytes.len() / 4;
    for (index, quad) in bytes.chunks(4).enumerate() {
        let pad = quad.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 0 && index + 1 != quads {
            return None;
        }
        let mut n = 0u32;
        for &b in &quad[..4 - pad] {
            let value = VALUES[usize::from(b)];
            if value == INVALID {
                return None;
            }
            n = (n << 6) | u32::from(value);
        }
        n <<= 6 * pad;
        let decoded = n.to_be_bytes();
        let keep = 3 - pad;
        if decoded[1 + keep..].iter().any(|&b| b != 0) {
            return None;
        }
        out.extend_from_slice(&decoded[1..=keep]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_is_strict() {
        for len in 0u8..20 {
            let bytes: Vec<u8> = (0..len)
                .map(|i| i.wrapping_mul(37).wrapping_add(11))
                .collect();
            let text = encode(&bytes);
            assert_eq!(decoded_len(&text), Some(bytes.len()), "{text}");
            assert_eq!(decode(&text), Some(bytes), "{text}");
        }
        assert_eq!(encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(encode(b"fo"), "Zm8=");
        assert_eq!(encode(&[0xFB, 0xFF]), "+/8=");
        assert_eq!(decode("+/8="), Some(vec![0xFB, 0xFF]));
        for bad in [
            "Zm8",
            "Zm9=",
            "Z===",
            "Zm==Zm8=",
            "Zm8 ",
            "Zm8!",
            "Zm8\u{e9}",
        ] {
            assert_eq!(decode(bad), None, "{bad}");
        }
        assert_eq!(decoded_len("Z==="), None);
        assert_eq!(decoded_len(""), Some(0));
    }
}
