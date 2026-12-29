//! Blosc 1. It cuts a chunk into blocks that fit into a processor's cache, shuffles the
//! bytes or bits of the samples in each block, and compresses the result.
//!
//! A header of sixteen bytes comes first, then the position of every block. A block is one
//! stream, or one for each byte of a sample if it was split. A stream is its length and its
//! content. Content that is as long as what it stands for is not compressed.
//!
//! The rules follow c-blosc 1.21.7.

use std::ops::Range;

use super::{DecodeError, Memory, Tables, blosclz, deflate, lz4, reserved, room, shuffle, zstd};

const DAMAGED: DecodeError = DecodeError::Damaged("Blosc");

const HEADER: usize = 16;

const SHUFFLED_BYTES: u8 = 0x01;
const NOT_COMPRESSED: u8 = 0x02;
const SHUFFLED_BITS: u8 = 0x04;
const UNKNOWN: u8 = 0x08;
const NOT_SPLIT: u8 = 0x10;

/// The bytes in a sample are a number of one byte.
const LARGEST_SAMPLE: usize = 255;

#[derive(Debug)]
struct Header {
    /// `None` if the content follows the header as it is.
    compressor: Option<Compressor>,
    shuffle: Shuffle,
    /// Whether large blocks have a stream for each byte of a sample.
    split: bool,
    /// Bytes in a sample, at least one.
    sample: usize,
    /// Plain bytes in a block, at least one. The last block may have fewer.
    block: usize,
    /// Plain bytes in the chunk.
    size: usize,
    /// Stored bytes in the chunk, with the header.
    stored: usize,
}

#[derive(Clone, Copy, Debug)]
enum Compressor {
    BloscLz,
    /// `lz4hc` as well: it is only another way to write the same.
    Lz4,
    Zlib,
    Zstd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shuffle {
    Nothing,
    Bytes,
    Bits,
}

impl Header {
    /// Reads the header of a chunk that is here as a whole.
    fn of_all(stored: &[u8]) -> Result<Self, DecodeError> {
        let header = Self::read(stored)?;
        if header.stored == stored.len() { Ok(header) } else { Err(DAMAGED) }
    }

    fn read(start: &[u8]) -> Result<Self, DecodeError> {
        let (words, _) = start.as_chunks::<4>();
        let &[[version, compressor_version, flags, sample], size, block, stored] =
            words.first_chunk().ok_or(DAMAGED)?;
        let [size, block, stored] =
            [size, block, stored].map(|word| u32::from_le_bytes(word) as usize);
        match version {
            2 => {}
            3..=5 => return Err(DecodeError::Unsupported("Blosc 2")),
            _ => return Err(DAMAGED),
        }
        if flags & UNKNOWN != 0 || sample == 0 || !(1..=size).contains(&block) {
            return Err(DAMAGED);
        }
        let compressor = if flags & NOT_COMPRESSED != 0 {
            None
        } else {
            // So far there is only version 1 of every compressor.
            Some(match (flags >> 5, compressor_version) {
                (0, 1) => Compressor::BloscLz,
                (1, 1) => Compressor::Lz4,
                (2, _) => return Err(DecodeError::Unsupported("Blosc with snappy")),
                (3, 1) => Compressor::Zlib,
                (4, 1) => Compressor::Zstd,
                _ => return Err(DAMAGED),
            })
        };
        // Some writers ask for shuffled bytes even if a sample has only one.
        let shuffle = if flags & SHUFFLED_BYTES != 0 && sample > 1 {
            Shuffle::Bytes
        } else if flags & SHUFFLED_BITS != 0 {
            Shuffle::Bits
        } else {
            Shuffle::Nothing
        };
        let split = flags & NOT_SPLIT == 0;
        Ok(Self { compressor, shuffle, split, sample: sample.into(), block, size, stored })
    }
}

/// Where the blocks of a chunk are. Every chunk begins with that, so some of its blocks can be
/// fetched without the others.
#[derive(Debug)]
pub(crate) struct Table {
    /// The first four bytes of the chunk, which say how the blocks were written.
    kind: [u8; 4],
    /// Plain bytes in the chunk.
    size: usize,
    /// Plain bytes in a block. The last one may have fewer.
    block: usize,
    /// Stored bytes in the chunk.
    stored: usize,
    /// The stored bytes of every block.
    places: Vec<Range<u32>>,
}

/// What the first bytes of a chunk tell.
#[derive(Debug)]
pub(crate) enum Start {
    Table(Table),
    /// The table goes on. There are more blocks than expected, with so many plain bytes each.
    Unfinished {
        block: usize,
    },
}

/// The blocks that hold some of the plain bytes of a chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Blocks {
    pub(crate) numbers: Range<usize>,
    /// Plain bytes in all of them.
    pub(crate) size: usize,
    /// Where the wanted bytes are in there.
    pub(crate) wanted: Range<usize>,
}

impl Table {
    /// Chunks that are not compressed have no blocks. For them this size serves as well as any.
    const PLAIN_BLOCK: usize = 64 << 10;

    /// How much of a chunk with `size` plain bytes has to be read for its table, if its blocks
    /// have at least `block` plain bytes.
    pub(crate) const fn bytes(size: u64, block: u64) -> u64 {
        HEADER as u64 + size.div_ceil(block) * size_of::<u32>() as u64
    }

    /// Reads the table at the beginning of a chunk, which should have `expected` plain bytes.
    pub(crate) fn read(start: &[u8], expected: usize) -> Result<Start, DecodeError> {
        let Header { compressor, size, block, stored, .. } = Header::read(start)?;
        if size != expected {
            return Err(DecodeError::Size { expected, found: size });
        }
        let &kind = start.first_chunk().ok_or(DAMAGED)?;
        let content = start.get(HEADER..).ok_or(DAMAGED)?;
        let number = |bytes: usize| u32::try_from(bytes).map_err(|_| DAMAGED);
        if compressor.is_none() {
            if HEADER.checked_add(size) != Some(stored) {
                return Err(DAMAGED);
            }
            let block = Self::PLAIN_BLOCK.min(size);
            let places = (HEADER..stored)
                .step_by(block)
                .map(|start| Ok(number(start)?..number(stored.min(start + block))?))
                .collect::<Result<_, _>>()?;
            return Ok(Start::Table(Self { kind, size, block, stored, places }));
        }
        let count = size.div_ceil(block);
        let Some(positions) = content.as_chunks::<4>().0.get(..count) else {
            return Ok(Start::Unfinished { block });
        };
        // If several threads have written them, the blocks are in the order in which these were
        // done. So a block ends where the next one of those behind it begins.
        let mut starts: Vec<u32> = positions.iter().map(|word| u32::from_le_bytes(*word)).collect();
        let places = starts.clone();
        starts.sort_unstable();
        starts.push(number(stored)?);
        let is_sound = starts.is_sorted_by(|a, b| a < b)
            && starts.first().is_some_and(|&first| first as usize >= HEADER + 4 * count);
        if !is_sound {
            return Err(DAMAGED);
        }
        let end = |start: u32| starts.get(starts.partition_point(|&other| other <= start)).copied();
        let places = places.iter().map(|&start| start..end(start).unwrap_or(start)).collect();
        Ok(Start::Table(Self { kind, size, block, stored, places }))
    }

    /// Plain bytes in a block.
    pub(crate) const fn block(&self) -> usize {
        self.block
    }

    /// Stored bytes in the chunk.
    pub(crate) const fn stored(&self) -> usize {
        self.stored
    }

    /// The memory it takes.
    pub(crate) const fn memory(&self) -> usize {
        size_of::<Range<u32>>() * self.places.capacity()
    }

    /// The blocks that hold these plain bytes.
    pub(crate) fn blocks(&self, plain: &Range<usize>) -> Blocks {
        let numbers = plain.start / self.block..plain.end.div_ceil(self.block);
        let start = numbers.start * self.block;
        Blocks {
            size: (numbers.end * self.block).min(self.size) - start,
            wanted: plain.start - start..plain.end - start,
            numbers,
        }
    }

    /// The stored bytes of a block.
    pub(crate) fn place(&self, number: usize) -> Range<u32> {
        self.places.get(number).cloned().unwrap_or_default()
    }

    /// A chunk that has only some of the blocks of this one. `content` has their stored bytes,
    /// one after the other.
    pub(crate) fn chunk<'a>(
        &self,
        blocks: &Blocks,
        content: impl Iterator<Item = &'a [u8]>,
    ) -> Result<Vec<u8>, DecodeError> {
        let [version, compressor_version, mut flags, sample] = self.kind;
        let is_plain = flags & NOT_COMPRESSED != 0;
        let count = if is_plain { 0 } else { blocks.numbers.len() };
        // A last block that is shorter than the others was not split. Alone it would look like
        // one that is as long as all of them, so we have to say it.
        if blocks.size < self.block {
            flags |= NOT_SPLIT;
        }
        let places = self.places.get(blocks.numbers.clone()).ok_or(DAMAGED)?;
        let stored: usize = places.iter().map(|place| place.len()).sum();
        let stored = HEADER + 4 * count + stored;
        let word = |bytes: usize| u32::try_from(bytes).map_err(|_| DAMAGED);
        let mut chunk = reserved(stored)?;
        chunk.extend([version, compressor_version, flags, sample]);
        chunk.extend(word(blocks.size)?.to_le_bytes());
        chunk.extend(word(self.block.min(blocks.size))?.to_le_bytes());
        chunk.extend(word(stored)?.to_le_bytes());
        let mut start = HEADER + 4 * count;
        for place in places.iter().take(count) {
            chunk.extend(word(start)?.to_le_bytes());
            start += place.len();
        }
        for content in content {
            chunk.extend_from_slice(content);
        }
        if chunk.len() == stored { Ok(chunk) } else { Err(DAMAGED) }
    }
}

/// How much room the content needs, at most `limit`.
pub(super) fn need(stored: &[u8], limit: usize) -> Result<usize, DecodeError> {
    let size = Header::of_all(stored)?.size;
    if size > limit {
        return Err(DecodeError::TooLarge);
    }
    // No compressor beats Zstandard, which can make 128 KiB of four bytes.
    if size > stored.len().saturating_mul((128 << 10) / 4) {
        return Err(DAMAGED);
    }
    Ok(size)
}

/// Decodes a chunk. Returns the plain size.
pub(super) fn decode(
    stored: &[u8],
    plain: &mut [u8],
    memory: &mut Memory,
) -> Result<usize, DecodeError> {
    let header = Header::of_all(stored)?;
    let plain = plain.get_mut(..header.size).ok_or(DecodeError::TooLarge)?;
    let content = &stored[HEADER..];
    let Some(compressor) = header.compressor else {
        if content.len() != plain.len() {
            return Err(DAMAGED);
        }
        plain.copy_from_slice(content);
        return Ok(header.size);
    };
    let blocks = plain.chunks_mut(header.block);
    let positions = content.as_chunks::<4>().0.get(..blocks.len()).ok_or(DAMAGED)?;
    let mut streams = Streams { rest: &[], left: content.len() - size_of_val(positions) };
    for (block, position) in blocks.zip(positions) {
        streams.rest = stored.get(u32::from_le_bytes(*position) as usize..).ok_or(DAMAGED)?;
        decode_block(&header, compressor, &mut streams, block, memory)?;
    }
    Ok(header.size)
}

/// Decodes a block. Its streams are the next ones.
fn decode_block(
    header: &Header,
    compressor: Compressor,
    streams: &mut Streams<'_>,
    plain: &mut [u8],
    memory: &mut Memory,
) -> Result<(), DecodeError> {
    let samples = plain.len() / header.sample;
    // c-blosc does not split where it would not pay: short blocks and large samples.
    let split =
        header.split && plain.len() == header.block && samples >= 128 && header.sample <= 16;
    if split && !plain.len().is_multiple_of(header.sample) {
        return Err(DAMAGED);
    }
    let shuffle = match header.shuffle {
        // Only whole samples take part, and in bits only groups of eight samples. A block
        // for which that does not work out was left as it is.
        Shuffle::Bits if !samples.is_multiple_of(8) => Shuffle::Nothing,
        _ if samples == 0 => Shuffle::Nothing,
        shuffle => shuffle,
    };
    let tables = &mut memory.tables;
    if shuffle == Shuffle::Nothing {
        let stream = if split { samples } else { plain.len() };
        for plain in plain.chunks_exact_mut(stream) {
            let stream = streams.take()?;
            if stream.len() == plain.len() {
                plain.copy_from_slice(stream);
            } else {
                unpack(compressor, stream, plain, tables)?;
            }
        }
        return Ok(());
    }

    let room = room(&mut memory.block, plain.len())?;
    let mut parts: [&[u8]; LARGEST_SAMPLE] = [&[]; LARGEST_SAMPLE];
    let mut rest: &[u8] = &[];
    if split {
        for (part, room) in parts.iter_mut().zip(room.chunks_exact_mut(samples)) {
            *part = unpacked(compressor, streams.take()?, room, tables)?;
        }
    } else {
        let block = unpacked(compressor, streams.take()?, room, tables)?;
        let (whole, after) = block.split_at(samples * header.sample);
        for (part, bytes) in parts.iter_mut().zip(whole.chunks_exact(samples)) {
            *part = bytes;
        }
        rest = after;
    }
    let (plain, end) = plain.split_at_mut(plain.len() - rest.len());
    end.copy_from_slice(rest);
    let parts = &parts[..header.sample];
    if shuffle == Shuffle::Bits {
        shuffle::join_bits(parts, plain);
    } else {
        shuffle::join_bytes(parts, plain);
    }
    Ok(())
}

/// The streams of a chunk.
struct Streams<'a> {
    /// What begins with the next stream.
    rest: &'a [u8],
    /// The bytes that are left for streams, wherever they are. A writer puts every stream into
    /// the chunk once. If many blocks could point at the same one, a small file would keep the
    /// reader busy for minutes.
    left: usize,
}

impl<'a> Streams<'a> {
    fn take(&mut self) -> Result<&'a [u8], DecodeError> {
        let (length, rest) = self.rest.split_first_chunk::<4>().ok_or(DAMAGED)?;
        let length = u32::from_le_bytes(*length) as usize;
        let (stream, rest) = rest.split_at_checked(length).ok_or(DAMAGED)?;
        self.left = self.left.checked_sub(4 + length).ok_or(DAMAGED)?;
        self.rest = rest;
        Ok(stream)
    }
}

/// The content of a stream. If it is not compressed, that is the stream itself and nothing
/// is copied. If it is, it goes into `room`.
fn unpacked<'a>(
    compressor: Compressor,
    stream: &'a [u8],
    room: &'a mut [u8],
    tables: &mut Tables,
) -> Result<&'a [u8], DecodeError> {
    if stream.len() == room.len() {
        return Ok(stream);
    }
    unpack(compressor, stream, room, tables)?;
    Ok(room)
}

/// Decodes a compressed stream, which has to fill `plain`.
fn unpack(
    compressor: Compressor,
    stream: &[u8],
    plain: &mut [u8],
    tables: &mut Tables,
) -> Result<(), DecodeError> {
    // Content that does not become shorter is stored as it is.
    if stream.len() > plain.len() {
        return Err(DAMAGED);
    }
    let size = match compressor {
        Compressor::BloscLz => blosclz::decode(stream, plain),
        Compressor::Lz4 => lz4::block(stream, plain),
        Compressor::Zlib => deflate::zlib(stream, plain, &mut tables.inflate),
        Compressor::Zstd => zstd::decode(stream, plain, &mut tables.zstd),
    };
    match size {
        Ok(size) if size == plain.len() => Ok(()),
        Ok(_) | Err(DecodeError::TooLarge) => Err(DAMAGED),
        Err(error) => Err(error),
    }
}
