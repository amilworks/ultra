//! CRC-32C, the checksum of Zarr's `crc32c` codec and of shard indexes.

use super::DecodeError;

/// Tables for eight bytes at a time.
static TABLES: [[u32; 256]; 8] = tables();

#[expect(clippy::indexing_slicing, reason = "checked by the compiler, this runs at compile time")]
#[expect(clippy::cast_possible_truncation, reason = "the counter stays below 256")]
const fn tables() -> [[u32; 256]; 8] {
    let mut tables = [[0; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut value = i as u32;
        let mut bit = 0;
        while bit < 8 {
            value = if value & 1 == 1 { (value >> 1) ^ 0x82f6_3b78 } else { value >> 1 };
            bit += 1;
        }
        tables[0][i] = value;
        i += 1;
    }
    let mut table = 1;
    while table < 8 {
        let mut i = 0;
        while i < 256 {
            let before = tables[table - 1][i];
            tables[table][i] = (before >> 8) ^ tables[0][(before & 0xff) as usize];
            i += 1;
        }
        table += 1;
    }
    tables
}

/// The checksum of `bytes`.
pub(crate) fn crc32c(bytes: &[u8]) -> u32 {
    let look_up = |table: usize, byte: u8| {
        TABLES.get(table).and_then(|t| t.get(usize::from(byte))).copied().unwrap_or(0)
    };
    let mut sum = !0_u32;
    let (words, rest) = bytes.as_chunks::<8>();
    for &[a, b, c, d, e, f, g, h] in words {
        let [a, b, c, d] = (u32::from_le_bytes([a, b, c, d]) ^ sum).to_le_bytes();
        sum = look_up(7, a)
            ^ look_up(6, b)
            ^ look_up(5, c)
            ^ look_up(4, d)
            ^ look_up(3, e)
            ^ look_up(2, f)
            ^ look_up(1, g)
            ^ look_up(0, h);
    }
    for &byte in rest {
        let [low, ..] = sum.to_le_bytes();
        sum = (sum >> 8) ^ look_up(0, low ^ byte);
    }
    !sum
}

/// The bytes in front of their checksum, if it matches.
pub(super) fn checked(stored: &[u8]) -> Result<&[u8], DecodeError> {
    let (content, sum) = stored.split_last_chunk().ok_or(DecodeError::Damaged("crc32c"))?;
    if crc32c(content) == u32::from_le_bytes(*sum) {
        Ok(content)
    } else {
        Err(DecodeError::Checksum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test vectors of RFC 3720, appendix B.4.
    #[test]
    fn known_checksums() {
        assert_eq!(crc32c(&[0; 32]), 0x8a91_36aa);
        assert_eq!(crc32c(&[0xff; 32]), 0x62a8_ab43);
        assert_eq!(crc32c(&(0..32).collect::<Vec<u8>>()), 0x46dd_794e);
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
        assert_eq!(crc32c(b""), 0);
    }
}
