//! BloscLZ, the compression that Blosc brings along. It descends from FastLZ.
//!
//! A stream is a sequence of runs and matches, each after a code. Codes below 32 announce a
//! run: that many bytes, plus one, follow as they are. In other codes the upper three bits
//! are the length of a match and the lower five bits begin the distance to it. A stream
//! starts and ends with a run.

use super::DecodeError;

const DAMAGED: DecodeError = DecodeError::Damaged("BloscLZ");

/// Distances from here on are written in full, in two more bytes.
const FAR: usize = 0x1fff;

/// Decodes a stream. Returns the plain size.
pub(super) fn decode(stored: &[u8], plain: &mut [u8]) -> Result<usize, DecodeError> {
    decoded(stored, plain).ok_or(DAMAGED)
}

fn decoded(mut stored: &[u8], plain: &mut [u8]) -> Option<usize> {
    // The upper bits of the first code mark the format.
    let mut code = stored.split_off_first()? & 0x1f;
    let mut at = 0;
    loop {
        if code < 32 {
            let length = usize::from(code) + 1;
            copy_run(stored, &mut plain[at..], length)?;
            stored = &stored[length..];
            at += length;
            let Some(&next) = stored.split_off_first() else { return Some(at) };
            code = next;
        } else {
            let mut length = usize::from(code >> 5) + 2;
            let mut distance = usize::from(code & 0x1f) << 8;
            if code >> 5 == 7 {
                loop {
                    let more = *stored.split_off_first()?;
                    length += usize::from(more);
                    // Also keeps the sum of many bytes from overflowing.
                    if length > plain.len() {
                        return None;
                    }
                    if more < 0xff {
                        break;
                    }
                }
            }
            distance += usize::from(*stored.split_off_first()?);
            if distance == FAR {
                let (further, after) = stored.split_first_chunk::<2>()?;
                distance += usize::from(u16::from_be_bytes(*further));
                stored = after;
            }
            copy_match(plain, at, distance + 1, length)?;
            at += length;
            code = *stored.split_off_first()?;
        }
    }
}

/// Copies `length` bytes, at most 32, to the front of `plain`.
///
/// If there is room, it always copies 32 bytes: a fixed size takes two instructions, any
/// other a call. What is too much is overwritten later or not counted.
#[inline(always)]
fn copy_run(stored: &[u8], plain: &mut [u8], length: usize) -> Option<()> {
    if let (Some(run), Some(out)) = (stored.first_chunk::<32>(), plain.first_chunk_mut()) {
        *out = *run;
    } else {
        plain.get_mut(..length)?.copy_from_slice(stored.get(..length)?);
    }
    Some(())
}

/// Repeats `length` bytes from `distance` bytes back. If the match is longer than the
/// distance, it repeats what it has just written.
#[inline(always)]
fn copy_match(plain: &mut [u8], at: usize, distance: usize, length: usize) -> Option<()> {
    let from = at.checked_sub(distance)?;
    if length > plain.len() - at {
        return None;
    }
    // Most matches are short.
    if length <= 16 && copy_piece::<16>(plain, from, at).is_some()
        || length <= 8 && copy_piece::<8>(plain, from, at).is_some()
    {
        return Some(());
    }
    if distance == 1 {
        let byte = plain[from];
        plain[at..at + length].fill(byte);
        return Some(());
    }
    // Every copy doubles what can be copied next.
    let mut done = 0;
    while done < length {
        let piece = (distance + done).min(length - done);
        plain.copy_within(from..from + piece, at + done);
        done += piece;
    }
    Some(())
}

/// Copies `N` bytes, unless the two pieces overlap or one of them does not fit.
#[inline(always)]
fn copy_piece<const N: usize>(plain: &mut [u8], from: usize, to: usize) -> Option<()> {
    let (before, out) = plain.split_at_mut(to);
    *out.first_chunk_mut::<N>()? = *before[from..].first_chunk()?;
    Some(())
}
