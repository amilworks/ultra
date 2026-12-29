//! LZ4 blocks. They have neither a header nor a checksum.

use blosc_decode::lz4::{Error, decompress_into};

use super::DecodeError;

const DAMAGED: DecodeError = DecodeError::Damaged("LZ4");

/// How much room the content needs, at most `limit`.
pub(super) fn need(stored: &[u8], limit: usize) -> Result<usize, DecodeError> {
    let (size, block) = split(stored)?;
    if size > limit {
        return Err(DecodeError::TooLarge);
    }
    // The best that a byte can do is to make a match longer by 255 bytes.
    if size > block.len().saturating_mul(255) {
        return Err(DAMAGED);
    }
    Ok(size)
}

/// Decodes a block after its plain size. Returns the plain size.
pub(super) fn decode(stored: &[u8], plain: &mut [u8]) -> Result<usize, DecodeError> {
    let (size, stored) = split(stored)?;
    let plain = plain.get_mut(..size).ok_or(DecodeError::TooLarge)?;
    match block(stored, plain) {
        Ok(found) if found == size => Ok(size),
        _ => Err(DAMAGED),
    }
}

/// The plain size, a 32-bit number in front, and the block behind it. That is what
/// `numcodecs` writes.
fn split(stored: &[u8]) -> Result<(usize, &[u8]), DecodeError> {
    let (size, block) = stored.split_first_chunk::<4>().ok_or(DAMAGED)?;
    Ok((u32::from_le_bytes(*size) as usize, block))
}

/// Decodes a block, which ends where `stored` ends. Returns the plain size.
pub(super) fn block(stored: &[u8], plain: &mut [u8]) -> Result<usize, DecodeError> {
    decompress_into(stored, plain).map_err(|error| match error {
        Error::OutputTooSmall => DecodeError::TooLarge,
        _ => DAMAGED,
    })
}
