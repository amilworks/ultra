//! gzip (RFC 1952) and zlib (RFC 1950). Both are deflate data with a header in front and a
//! checksum at the end.

use blosc_decode::zlib::{Error, ZlibScratch, adler32, decompress_raw_into};
use crc32fast::hash as crc32;

use super::DecodeError;

const GZIP: DecodeError = DecodeError::Damaged("gzip");
const ZLIB: DecodeError = DecodeError::Damaged("zlib");

/// How much room the content needs, at most `limit`. Neither format says it in front.
pub(super) fn need(stored: &[u8], limit: usize) -> Result<usize, DecodeError> {
    // The longest match has 258 bytes, and the shortest code for it takes two bits.
    Ok(stored.len().saturating_mul(4 * 258).min(limit))
}

/// Decodes a gzip file. It consists of one or more members, whose contents follow each
/// other. Returns the plain size.
pub(super) fn gzip(
    stored: &[u8],
    plain: &mut [u8],
    tables: &mut ZlibScratch,
) -> Result<usize, DecodeError> {
    let mut rest = stored;
    let mut size = 0;
    loop {
        let body = after_gzip_header(rest).ok_or(GZIP)?;
        let plain = &mut plain[size..];
        let (read, written) = inflate(body, plain, tables, GZIP)?;
        let (&[a, b, c, d, e, f, g, h], after) =
            body[read..].split_first_chunk::<8>().ok_or(GZIP)?;
        if crc32(&plain[..written]) != u32::from_le_bytes([a, b, c, d]) {
            return Err(DecodeError::Checksum);
        }
        // A length that does not fit into 32 bits is longer than any chunk.
        if u32::try_from(written) != Ok(u32::from_le_bytes([e, f, g, h])) {
            return Err(GZIP);
        }
        size += written;
        // Some writers fill up with zeros, and gzip itself skips them.
        let zeros = after.iter().take_while(|&&byte| byte == 0).count();
        rest = &after[zeros..];
        if rest.is_empty() {
            return Ok(size);
        }
    }
}

/// What follows the header of a gzip member.
fn after_gzip_header(member: &[u8]) -> Option<&[u8]> {
    const HEADER_CHECKSUM: u8 = 0x02;
    const EXTRA: u8 = 0x04;
    const NAME: u8 = 0x08;
    const COMMENT: u8 = 0x10;
    const UNKNOWN: u8 = 0xe0;

    let (&[0x1f, 0x8b, 8, flags, ..], mut rest) = member.split_first_chunk::<10>()? else {
        return None;
    };
    if flags & UNKNOWN != 0 {
        return None;
    }
    if flags & EXTRA != 0 {
        let (length, after) = rest.split_first_chunk::<2>()?;
        rest = after.get(usize::from(u16::from_le_bytes(*length))..)?;
    }
    for text in [NAME, COMMENT] {
        if flags & text != 0 {
            let end = rest.iter().position(|&byte| byte == 0)?;
            rest = &rest[end + 1..];
        }
    }
    if flags & HEADER_CHECKSUM != 0 {
        let header = &member[..member.len() - rest.len()];
        let (checksum, after) = rest.split_first_chunk::<2>()?;
        if crc32(header) & 0xffff != u32::from(u16::from_le_bytes(*checksum)) {
            return None;
        }
        rest = after;
    }
    Some(rest)
}

/// Decodes a zlib stream. Like zlib itself it does not mind bytes behind the end, and
/// ignores the window in the header: deflate can refer back by 32 KiB at most, and that much
/// is always at hand. Returns the plain size.
pub(super) fn zlib(
    stored: &[u8],
    plain: &mut [u8],
    tables: &mut ZlibScratch,
) -> Result<usize, DecodeError> {
    const DICTIONARY: u8 = 0x20;

    let (&[method, flags], body) = stored.split_first_chunk::<2>().ok_or(ZLIB)?;
    if method & 0x0f != 8 || method >> 4 > 7 || u16::from_be_bytes([method, flags]) % 31 != 0 {
        return Err(ZLIB);
    }
    if flags & DICTIONARY != 0 {
        return Err(DecodeError::Unsupported("zlib with a dictionary"));
    }
    let (read, written) = inflate(body, plain, tables, ZLIB)?;
    let checksum = body[read..].first_chunk().ok_or(ZLIB)?;
    if adler32(&plain[..written]) != u32::from_be_bytes(*checksum) {
        return Err(DecodeError::Checksum);
    }
    Ok(written)
}

/// Decodes deflate data. Returns how many bytes were read and how many were written.
fn inflate(
    stored: &[u8],
    plain: &mut [u8],
    tables: &mut ZlibScratch,
    damaged: DecodeError,
) -> Result<(usize, usize), DecodeError> {
    decompress_raw_into(stored, plain, tables).map_err(|error| match error {
        Error::OutputTooSmall => DecodeError::TooLarge,
        _ => damaged,
    })
}
