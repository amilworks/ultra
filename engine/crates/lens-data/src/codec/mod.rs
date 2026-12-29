//! From stored bytes to plain bytes.
//!
//! Every decoder is told how large its result may be, and stops when the data asks for
//! more. Before memory is reserved, the stored bytes are asked how much they can stand for.
//! So a file cannot make us reserve what its metadata did not announce, and a damaged chunk
//! of a few bytes cannot make us reserve all that was announced.
//!
//! Which part is our own and which is not, and why: `docs/adr/0011-decoders.md`.

mod blosc;
mod blosclz;
mod checksum;
mod deflate;
mod lz4;
mod shuffle;
mod zstd;

#[cfg(test)]
pub(crate) mod tests;

use blosc_decode::{zlib::ZlibScratch, zstd::ZstdScratch};

pub(crate) use blosc::{Blocks, Start, Table};
pub(crate) use checksum::crc32c;

use crate::zarr::Codec;

/// Why a chunk cannot be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DecodeError {
    /// The bytes do not follow the format.
    #[error("{0} data is damaged")]
    Damaged(&'static str),
    /// The bytes are fine, but this reader cannot decode them. The metadata did not say so.
    #[error("{0} is not supported")]
    Unsupported(&'static str),
    /// There is not enough memory for the result. This may pass.
    #[error("there is not enough memory")]
    Memory,
    /// The checksum does not match.
    #[error("the checksum does not match")]
    Checksum,
    /// The result would be larger than the metadata allows.
    #[error("a chunk is larger than the metadata says")]
    TooLarge,
    /// The result has another size than the metadata says.
    #[error("a chunk has {found} bytes instead of {expected}")]
    Size {
        /// What the metadata announces.
        expected: usize,
        /// What was found.
        found: usize,
    },
}

/// How much room the content of stored bytes needs, at most the given limit.
type Need = fn(&[u8], usize) -> Result<usize, DecodeError>;

/// Decodes into the front of a buffer, and says how much of it was filled.
type Undo = fn(&[u8], &mut [u8], &mut Memory) -> Result<usize, DecodeError>;

/// Turns stored chunks into plain ones. It keeps the working memory of the decoders between
/// chunks.
#[derive(Debug, Default)]
pub(crate) struct Decoder {
    memory: Memory,
    /// Buffers for what lies between two codecs.
    between: Vec<Vec<u8>>,
}

/// The working memory of a single decoder.
#[derive(Debug, Default)]
struct Memory {
    tables: Tables,
    /// A block of Blosc before its shuffle is undone.
    block: Vec<u8>,
}

#[derive(Debug, Default)]
struct Tables {
    zstd: ZstdScratch,
    inflate: ZlibScratch,
}

/// A buffer above this size is given back after every chunk. One large chunk would otherwise
/// hold the memory until the picture is closed.
const LARGEST_KEPT: usize = 16 << 20;

impl Decoder {
    /// Undoes `codecs` one after the other. The result has exactly `size` bytes.
    pub(crate) fn decode(
        &mut self,
        stored: &[u8],
        codecs: &[Codec],
        size: usize,
    ) -> Result<Vec<u8>, DecodeError> {
        let plain = self.undo_all(stored, codecs, size);
        self.between.retain(|buffer| buffer.len() <= LARGEST_KEPT);
        if self.memory.block.len() > LARGEST_KEPT {
            self.memory.block = Vec::new();
        }
        plain
    }

    fn undo_all(
        &mut self,
        stored: &[u8],
        codecs: &[Codec],
        size: usize,
    ) -> Result<Vec<u8>, DecodeError> {
        let Some((codec, rest)) = codecs.split_first() else {
            return copied(stored, size);
        };
        let (need, undo): (Need, Undo) = match codec {
            Codec::Crc32c => return self.undo_all(checksum::checked(stored)?, rest, size),
            Codec::Blosc => (blosc::need, blosc::decode),
            Codec::Zstd => (zstd::need, |stored, plain, memory| {
                zstd::decode(stored, plain, &mut memory.tables.zstd)
            }),
            Codec::Gzip => (deflate::need, |stored, plain, memory| {
                deflate::gzip(stored, plain, &mut memory.tables.inflate)
            }),
            Codec::Zlib => (deflate::need, |stored, plain, memory| {
                deflate::zlib(stored, plain, &mut memory.tables.inflate)
            }),
            Codec::Lz4 => (lz4::need, |stored, plain, _| lz4::decode(stored, plain)),
        };
        let limit = rest.iter().fold(size, |size, _| largest_stored(size));
        let need = need(stored, limit)?;
        if rest.is_empty() {
            let mut plain = zeroed(need)?;
            let found = undo(stored, &mut plain, &mut self.memory)?;
            return if found == size {
                Ok(plain)
            } else {
                Err(DecodeError::Size { expected: size, found })
            };
        }
        let mut buffer = self.between.pop().unwrap_or_default();
        let plain = room(&mut buffer, need)
            .and_then(|plain| undo(stored, plain, &mut self.memory))
            .and_then(|found| self.undo_all(&buffer[..found], rest, size));
        self.between.push(buffer);
        plain
    }
}

/// The most that a codec can make of `size` bytes.
///
/// Compression makes noise a little larger. The highest estimate is that of zlib for a
/// writer with very little memory, `n + n/8 + n/256 + n/512 + 4`. Headers come on top.
const fn largest_stored(size: usize) -> usize {
    size.saturating_add(size / 8 + size / 64 + 1024)
}

/// The content of a chunk that was stored as it is.
fn copied(stored: &[u8], size: usize) -> Result<Vec<u8>, DecodeError> {
    if stored.len() != size {
        return Err(DecodeError::Size { expected: size, found: stored.len() });
    }
    let mut plain = reserved(size)?;
    plain.extend_from_slice(stored);
    Ok(plain)
}

/// The first `size` bytes of a buffer that is replaced if it is too small. They may hold
/// anything.
fn room(buffer: &mut Vec<u8>, size: usize) -> Result<&mut [u8], DecodeError> {
    if buffer.len() < size {
        // First to give back, then to ask: there may not be room for both.
        *buffer = Vec::new();
        *buffer = zeroed(size)?;
    }
    Ok(&mut buffer[..size])
}

fn zeroed(size: usize) -> Result<Vec<u8>, DecodeError> {
    let mut bytes = reserved(size)?;
    bytes.resize(size, 0);
    Ok(bytes)
}

/// An empty vector with room for `size` bytes. Without the check, a browser would stop the
/// whole module when its memory is full.
fn reserved(size: usize) -> Result<Vec<u8>, DecodeError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(|_| DecodeError::Memory)?;
    Ok(bytes)
}
