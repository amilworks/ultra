//! Zstandard (RFC 8878).

use blosc_decode::zstd::{Error, ZstdScratch, decompress_frames_into, validate_frame_header};

use super::DecodeError;

const DAMAGED: DecodeError = DecodeError::Damaged("Zstandard");

/// The largest window that zstd itself accepts, close to 4 GiB. A window is how far back
/// data may refer. It costs no memory here, because the whole result is at hand.
const LARGEST_WINDOW: usize = 0xf000_0000;

/// How much room the content needs, at most `limit`.
///
/// Several frames may follow each other, and a frame need not say how large its content is.
/// But all of them consist of blocks, and a block says how much it can make.
pub(super) fn need(stored: &[u8], limit: usize) -> Result<usize, DecodeError> {
    let mut rest = stored;
    let mut need = 0_usize;
    while !rest.is_empty() {
        need = need.saturating_add(skip_frame(&mut rest)?);
    }
    Ok(need.min(limit))
}

/// Takes a frame off the front. Returns the most that it can make.
fn skip_frame(stored: &mut &[u8]) -> Result<usize, DecodeError> {
    let header = match validate_frame_header(stored, LARGEST_WINDOW) {
        Err(Error::SkippableFrame) => {
            // A note that some program has left for itself.
            let (_, rest) = stored.split_first_chunk::<4>().ok_or(DAMAGED)?;
            let (length, rest) = rest.split_first_chunk::<4>().ok_or(DAMAGED)?;
            *stored = rest.get(u32::from_le_bytes(*length) as usize..).ok_or(DAMAGED)?;
            return Ok(0);
        }
        header => header.map_err(explained)?,
    };
    let mut rest = &stored[header.header_len()..];
    let mut most = 0_usize;
    let mut last = false;
    while !last {
        let (&[a, b, c], content) = rest.split_first_chunk().ok_or(DAMAGED)?;
        let block = u32::from_le_bytes([a, b, c, 0]);
        let size = (block >> 3) as usize;
        let (plain, length) = match block >> 1 & 3 {
            0 => (size, size),
            1 => (size, 1), // a single byte, `size` times
            2 => (header.block_max_size(), size),
            _ => return Err(DAMAGED),
        };
        most = most.saturating_add(plain);
        rest = content.get(length..).ok_or(DAMAGED)?;
        last = block & 1 == 1;
    }
    if header.has_checksum() {
        rest = rest.get(4..).ok_or(DAMAGED)?;
    }
    if header.content_size().is_some_and(|size| size > most as u64) {
        return Err(DAMAGED);
    }
    *stored = rest;
    Ok(most)
}

/// Decodes one or more frames, whose contents follow each other. Returns the plain size.
pub(super) fn decode(
    stored: &[u8],
    plain: &mut [u8],
    tables: &mut ZstdScratch,
) -> Result<usize, DecodeError> {
    decompress_frames_into(stored, plain, LARGEST_WINDOW, tables).map_err(explained)
}

fn explained(error: Error) -> DecodeError {
    match error {
        Error::OutputTooSmall => DecodeError::TooLarge,
        Error::BadChecksum => DecodeError::Checksum,
        Error::AllocationFailed => DecodeError::Memory,
        Error::UnsupportedDictionary => DecodeError::Unsupported("Zstandard with a dictionary"),
        _ => DAMAGED,
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A frame with a window of 128 KiB. A block is its kind, its size and its content.
    pub(in super::super) fn zstd_frame(blocks: &[(usize, usize, &[u8])]) -> Vec<u8> {
        let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0, 0x38];
        for (i, &(kind, size, content)) in blocks.iter().enumerate() {
            let last = usize::from(i + 1 == blocks.len());
            frame.extend(&(size << 3 | kind << 1 | last).to_le_bytes()[..3]);
            frame.extend(content);
        }
        frame
    }

    /// Without a limit.
    fn most(stored: &[u8]) -> Result<usize, DecodeError> {
        need(stored, usize::MAX)
    }

    #[test]
    fn blocks_say_how_much_they_can_make() {
        let one = zstd_frame(&[(0, 3, b"abc"), (1, 500, b"a")]);
        assert_eq!(most(&one), Ok(503));
        let note = b"\x50\x2a\x4d\x18\x04\0\0\0note";
        assert_eq!(most(&[&one, &note[..], &one].concat()), Ok(1006));
        assert_eq!(need(&one, 100), Ok(100), "the limit counts");
        // Only the decoder knows what a compressed block holds.
        assert_eq!(most(&zstd_frame(&[(2, 3, b"abc"), (0, 1, b"d")])), Ok((128 << 10) + 1));
    }

    #[test]
    fn a_frame_without_an_end_is_damaged() {
        let checked =
            [&[0x28, 0xb5, 0x2f, 0xfd, 0x24, 5][..], &[5 << 3 | 1, 0, 0], b"hello", b"sum!"];
        let note = b"\x50\x2a\x4d\x18\x04\0\0\0note";
        for whole in [&zstd_frame(&[(1, 500, b"a"), (0, 3, b"abc")])[..], &checked.concat(), note] {
            assert!(most(whole).is_ok());
            for end in 1..whole.len() {
                assert_eq!(most(&whole[..end]), Err(DAMAGED), "{end} bytes of {whole:?}");
            }
        }
    }

    #[test]
    fn a_frame_that_cannot_hold_what_it_says_is_damaged() {
        let frame =
            |stated| [0x28, 0xb5, 0x2f, 0xfd, 0x20, stated, 5 << 3 | 1 << 1 | 1, 0, 0, b'a'];
        assert_eq!(most(&frame(5)), Ok(5));
        assert_eq!(most(&frame(6)), Err(DAMAGED));
        assert_eq!(most(&zstd_frame(&[(3, 0, b"")])), Err(DAMAGED), "nobody knows such a block");
    }

    #[test]
    fn errors_keep_their_meaning() {
        assert_eq!(explained(Error::AllocationFailed), DecodeError::Memory);
        assert_eq!(explained(Error::BadChecksum), DecodeError::Checksum);
        assert_eq!(explained(Error::OutputTooSmall), DecodeError::TooLarge);
        assert_eq!(explained(Error::Malformed), DAMAGED);
    }
}
