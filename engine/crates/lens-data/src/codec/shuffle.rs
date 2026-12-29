//! Undoes the shuffles of Blosc.
//!
//! Neighbouring samples are alike, most of all in their high bytes. A byte shuffle stores
//! byte 0 of all samples of a block, then byte 1 of all samples, and so on. A bit shuffle
//! does the same once more inside each of these parts: bit 0 of all samples, then bit 1,
//! up to bit 7.
//!
//! So there are as many parts as a sample has bytes, and a part has one byte for every
//! sample. Parts may lie anywhere: one that did not shrink is read where it is in the file.
//!
//! `VECTORS` says whether vector instructions do most of the work. That pays in browsers
//! only. The tests run both ways everywhere.

mod lanes;
#[cfg(test)]
mod tests;

use std::array;

/// Groups of eight samples whose bits are worked on together.
const ROW: usize = 64;

/// The samples in a row. Their bytes stay in the fastest cache.
const RUN: usize = 8 * ROW;

/// Puts byte-shuffled samples together. Part `j` holds byte `j` of every sample.
pub(super) fn join_bytes(parts: &[&[u8]], out: &mut [u8]) {
    join_bytes_with::<{ lanes::FAST }>(parts, out);
}

/// Puts bit-shuffled samples together. Part `j` holds byte `j` of every sample, bit by
/// bit. The number of samples is a multiple of eight.
pub(super) fn join_bits(parts: &[&[u8]], out: &mut [u8]) {
    join_bits_with::<{ lanes::FAST }>(parts, out);
}

fn join_bytes_with<const VECTORS: bool>(parts: &[&[u8]], out: &mut [u8]) {
    match *parts {
        // The compiler finds the best instructions for pairs by itself.
        [a, b] => join([a, b], out, 0),
        [a, b, c, d] => {
            let parts = [a, b, c, d];
            let done = if VECTORS { lanes::join(parts, lanes::weave4, out) } else { 0 };
            join(parts, out, done);
        }
        [a, b, c, d, e, f, g, h] => {
            let parts = [a, b, c, d, e, f, g, h];
            let done = if VECTORS { lanes::join(parts, lanes::weave8, out) } else { 0 };
            join(parts, out, done);
        }
        // No number has such a size, so this only has to be right.
        _ => {
            for (at, part) in parts.iter().enumerate() {
                spread(part, at, parts.len(), out);
            }
        }
    }
}

fn join_bits_with<const VECTORS: bool>(parts: &[&[u8]], out: &mut [u8]) {
    match *parts {
        [a] => straighten::<VECTORS>(a, 0, out),
        [a, b] => join_bits_of::<VECTORS, _>([a, b], out),
        [a, b, c, d] => join_bits_of::<VECTORS, _>([a, b, c, d], out),
        [a, b, c, d, e, f, g, h] => {
            join_bits_of::<VECTORS, _>([a, b, c, d, e, f, g, h], out);
        }
        _ => {
            let size = parts.len();
            let mut bytes = [0; RUN];
            for (at, part) in parts.iter().enumerate() {
                for (run, out) in out.chunks_mut(RUN * size).enumerate() {
                    let bytes = &mut bytes[..out.len() / size];
                    straighten::<VECTORS>(part, run * RUN, bytes);
                    spread(bytes, at, size, out);
                }
            }
        }
    }
}

fn join_bits_of<const VECTORS: bool, const N: usize>(parts: [&[u8]; N], out: &mut [u8]) {
    let mut bytes = [[0; RUN]; N];
    for (run, out) in out.chunks_mut(RUN * N).enumerate() {
        let samples = out.len() / N;
        for (bytes, part) in bytes.iter_mut().zip(parts) {
            straighten::<VECTORS>(part, run * RUN, &mut bytes[..samples]);
        }
        join_bytes_with::<VECTORS>(&bytes.each_ref().map(|bytes| &bytes[..samples]), out);
    }
}

/// Puts samples of `N` bytes together, from sample `done` on.
fn join<const N: usize>(parts: [&[u8]; N], out: &mut [u8], done: usize) {
    let (samples, _) = out.as_chunks_mut::<N>();
    let count = parts.iter().fold(samples.len(), |count, part| count.min(part.len()));
    // With equal lengths the compiler needs no checks in the loop, and can vectorise it.
    let samples = &mut samples[..count];
    let parts = parts.map(|part| &part[..count]);
    for i in done..count {
        for j in 0..N {
            samples[i][j] = parts[j][i];
        }
    }
}

/// Puts byte `at` of every sample in its place.
fn spread(part: &[u8], at: usize, size: usize, out: &mut [u8]) {
    for (place, &byte) in out.iter_mut().skip(at).step_by(size).zip(part) {
        *place = byte;
    }
}

/// Turns the bits of a part into bytes, beginning with sample `first`. Samples come in
/// groups of eight.
fn straighten<const VECTORS: bool>(part: &[u8], first: usize, out: &mut [u8]) {
    let plane = part.len() / 8;
    let groups = out.len() / 8;
    // One bit of eight samples in every byte.
    let planes: [&[u8]; 8] = array::from_fn(|bit| &part[bit * plane + first / 8..][..groups]);
    let done = if VECTORS { lanes::straighten(planes, out) } else { 0 };
    for (i, out) in out[done..].chunks_mut(RUN).enumerate() {
        let groups = out.len() / 8;
        let mut rows = [[0; ROW]; 8];
        for (row, plane) in rows.iter_mut().zip(planes) {
            row[..groups].copy_from_slice(&plane[done / 8 + i * ROW..][..groups]);
        }
        turn(&mut rows);
        // The bytes that come out lie like those of samples with eight bytes.
        join_bytes_with::<VECTORS>(&rows.each_ref().map(|row| &row[..groups]), out);
    }
}

/// Turns squares of eight by eight bits, which lie side by side in eight rows.
fn turn(rows: &mut [[u8; ROW]; 8]) {
    // Exchanges the corners of ever smaller squares ("Hacker's Delight", 7-3).
    for (size, low) in [(4, 0x0f), (2, 0x33), (1, 0x55)] {
        for k in (0..8).filter(|k| k & size == 0) {
            for i in 0..ROW {
                let differ = ((rows[k][i] >> size) ^ rows[k + size][i]) & low;
                rows[k][i] ^= differ << size;
                rows[k + size][i] ^= differ;
            }
        }
    }
}
