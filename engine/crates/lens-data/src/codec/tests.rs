//! All decoders, on chunks that the C libraries wrote.
//!
//! `tests/fixtures/make.py` made them with `numcodecs`, and says what they are.

use std::{ops::Range, sync::LazyLock};

use lens_testkit::Dice;
use proptest::prelude::*;
use serde::Deserialize;
use serde_json::Value;

use super::{zstd::tests::zstd_frame, *};

struct Chunk {
    name: String,
    codecs: Vec<Codec>,
    stored: &'static [u8],
    plain: Vec<u8>,
}

static CHUNKS: LazyLock<Vec<Chunk>> = LazyLock::new(|| {
    #[derive(Deserialize)]
    struct Index {
        entries: Vec<Entry>,
    }
    #[derive(Deserialize)]
    struct Entry {
        name: String,
        codecs: Vec<Value>,
        stored: [usize; 2],
        plain: [usize; 2],
        times: usize,
    }
    let bytes: &[u8] = include_bytes!("../../tests/fixtures/chunks.bin");
    let index = include_str!("../../tests/fixtures/chunks.json");
    let index: Index = serde_json::from_str(index).unwrap();
    let codec = |settings: &Value| {
        let setting = |key: &str| settings.get(key).and_then(Value::as_str);
        Codec::parse(setting("id").unwrap(), setting).unwrap()
    };
    let chunk = |entry: Entry| Chunk {
        name: entry.name,
        codecs: entry.codecs.iter().rev().map(codec).collect(),
        stored: &bytes[entry.stored[0]..][..entry.stored[1]],
        plain: bytes[entry.plain[0]..][..entry.plain[1]].repeat(entry.times),
    };
    index.entries.into_iter().map(chunk).collect()
});

const COMPRESSORS: [Codec; 5] = [Codec::Blosc, Codec::Zstd, Codec::Gzip, Codec::Zlib, Codec::Lz4];

fn chunk(name: &str) -> &'static Chunk {
    CHUNKS.iter().find(|chunk| chunk.name == name).unwrap()
}

impl Chunk {
    fn decode(&self, stored: &[u8]) -> Result<Vec<u8>, DecodeError> {
        Decoder::default().decode(stored, &self.codecs, self.plain.len())
    }

    /// What is wrong with the result, if something is.
    fn complaint(&self, found: &Result<Vec<u8>, DecodeError>) -> Option<String> {
        match found {
            Ok(found) if *found == self.plain => None,
            Ok(found) => {
                let place = found.iter().zip(&self.plain).position(|(a, b)| a != b);
                Some(format!("{}: wrong from byte {place:?} on", self.name))
            }
            Err(error) => Some(format!("{}: {error}", self.name)),
        }
    }
}

#[test]
fn chunks_of_real_writers_come_out_right() {
    // One decoder for all: nothing may be left over from the chunk before.
    let mut decoder = Decoder::default();
    let there_and_back = CHUNKS.iter().chain(CHUNKS.iter().rev());
    let complaints = there_and_back.filter_map(|chunk| {
        chunk.complaint(&decoder.decode(chunk.stored, &chunk.codecs, chunk.plain.len()))
    });
    assert_eq!(complaints.collect::<Vec<_>>(), [""; 0]);
    assert!(CHUNKS.len() > 100);
}

#[test]
fn a_planted_error_is_noticed() {
    // LZ4 has no checksum, and noise is stored as it is.
    let chunk = chunk("lz4, noise");
    let mut stored = chunk.stored.to_vec();
    stored[500] ^= 1;
    let place = 500 - (chunk.stored.len() - chunk.plain.len());
    assert_eq!(
        chunk.complaint(&chunk.decode(&stored)),
        Some(format!("lz4, noise: wrong from byte Some({place}) on"))
    );
}

#[test]
fn a_chunk_of_another_size_is_an_error() {
    for chunk in CHUNKS.iter() {
        let mut decoder = Decoder::default();
        let size = chunk.plain.len();
        let mut decode = |size| decoder.decode(chunk.stored, &chunk.codecs, size);
        assert_eq!(
            decode(size + 1),
            Err(DecodeError::Size { expected: size + 1, found: size }),
            "{}",
            chunk.name
        );
        let error = decode(size - 1).unwrap_err();
        assert!(
            matches!(error, DecodeError::TooLarge | DecodeError::Size { .. }),
            "{}: {error}",
            chunk.name
        );
    }
}

#[test]
fn no_part_of_a_chunk_passes_for_the_whole() {
    for chunk in CHUNKS.iter().filter(|chunk| chunk.stored.len() < 1100) {
        for end in 0..chunk.stored.len() {
            // Zeros at the end do not count.
            if let Ok(found) = chunk.decode(&chunk.stored[..end]) {
                assert!(chunk.name == "gzip filled up with zeros" && found == chunk.plain);
            }
        }
    }
}

#[test]
fn a_wrong_checksum_is_called_so() {
    for (name, place) in [
        ("zstd slow with checksum", 1),
        ("gzip slow", 5), // the length follows
        ("zlib slow", 1),
        ("checksum", 1),
    ] {
        let chunk = chunk(name);
        let mut stored = chunk.stored.to_vec();
        *stored.iter_mut().nth_back(place - 1).unwrap() ^= 1;
        assert_eq!(chunk.decode(&stored), Err(DecodeError::Checksum), "{name}");
    }
}

/// Formats with a checksum never return other bytes, whichever bit changes.
#[test]
fn a_checksum_finds_every_changed_bit() {
    for name in ["gzip", "zlib", "zstd slow with checksum", "checksum in zstd"] {
        let chunk = CHUNKS.iter().find(|chunk| chunk.name.starts_with(name)).unwrap();
        let mut decoder = Decoder::default();
        let mut stored = chunk.stored.to_vec();
        for bit in 0..stored.len() * 8 {
            stored[bit / 8] ^= 1 << (bit % 8);
            if let Ok(found) = decoder.decode(&stored, &chunk.codecs, chunk.plain.len()) {
                assert!(found == chunk.plain, "{name}: bit {bit}");
            }
            stored[bit / 8] ^= 1 << (bit % 8);
        }
    }
}

#[test]
fn too_little_memory_is_an_error() {
    assert_eq!(zeroed(usize::MAX), Err(DecodeError::Memory));
    let mut buffer = vec![1; 10];
    assert_eq!(room(&mut buffer, usize::MAX), Err(DecodeError::Memory));
    assert_eq!(room(&mut buffer, 20), Ok(&mut [0; 20][..]), "a smaller chunk still has a chance");
}

/// The metadata announces a chunk that fits into no machine. The answer is what is wrong with
/// it, and never that there is not enough memory.
#[test]
fn a_chunk_gets_no_more_memory_than_it_can_fill() {
    const ANNOUNCED: usize = usize::MAX / 2;
    let mut decoder = Decoder::default();
    for chunk in CHUNKS.iter() {
        let found = chunk.plain.len();
        assert_eq!(
            decoder.decode(chunk.stored, &chunk.codecs, ANNOUNCED),
            Err(DecodeError::Size { expected: ANNOUNCED, found }),
            "{}",
            chunk.name
        );
        for end in 0..chunk.stored.len().min(40) {
            let error = decoder.decode(&chunk.stored[..end], &chunk.codecs, ANNOUNCED).unwrap_err();
            assert_ne!(error, DecodeError::Memory, "{} up to byte {end}", chunk.name);
        }
    }
    for codec in COMPRESSORS {
        for garbage in [&b"\0\0\0\0"[..], b"\xff\xff\xff\x7f\0", b"<html>Not found</html>"] {
            for codecs in [&[codec][..], &[codec, codec], &[Codec::Gzip, codec]] {
                let error = decoder.decode(garbage, codecs, ANNOUNCED).unwrap_err();
                assert!(matches!(error, DecodeError::Damaged(_)), "{codecs:?}: {error}");
            }
        }
    }
    let kept = decoder.between.iter().map(Vec::len).max();
    assert!(kept < Some(2 << 20), "{kept:?} bytes for chunks of a few kB");
}

/// A number of 32 bits is quickly written. It counts for nothing against what the metadata
/// announce, or against what the bytes behind it can make.
#[test]
fn a_chunk_cannot_state_any_size() {
    const STATED: usize = i32::MAX as usize;
    let lz4 = [&i32::MAX.to_le_bytes()[..], b"\x10a"].concat();
    assert_eq!(lz4::need(&lz4, STATED - 1), Err(DecodeError::TooLarge));
    assert_eq!(lz4::need(&lz4, STATED), Err(DecodeError::Damaged("LZ4")));
    let blosc = blosc(1 << 5, 1, [STATED, STATED], &[0], &[b"\x10a"]);
    assert_eq!(blosc::need(&blosc, STATED - 1), Err(DecodeError::TooLarge));
    assert_eq!(blosc::need(&blosc, STATED), Err(DecodeError::Damaged("Blosc")));
}

/// Empty parts of a picture shrink to almost nothing, here as the C libraries write them. What we
/// believe a chunk to stand for must leave room for that.
#[test]
fn flat_chunks_shrink_the_most() {
    let flat = vec![0; 4 << 20];
    let long = |front: &[u8], byte, times, end: &[u8]| [front, &vec![byte; times], end].concat();
    let front = b"\x78\xda\xed\xc1\x01\x01\0\0\0\x82\x20\xff\xaf\x6e\x48\x40\x01";
    let zlib = long(front, 0, 4063, b"\x7c\x1b\x03\xc0\0\x01");
    let lz4 = long(b"\0\0\x40\0\x1f\0\x01\0", 0xff, 16_448, b"\x27\x50\0\0\0\0\0");
    let zstd = zstd_frame(&[(1, 128 << 10, &[0][..]); 32]);
    for (codec, compressor, stored, stream) in [
        (Codec::Lz4, 1, &lz4, &lz4[4..]),
        (Codec::Zlib, 3, &zlib, &zlib),
        (Codec::Zstd, 4, &zstd, &zstd),
    ] {
        let blosc = blosc(compressor << 5 | 0x10, 1, [flat.len(); 2], &[0], &[stream]);
        for (codec, stored) in [(codec, stored), (Codec::Blosc, &blosc)] {
            let found = Decoder::default().decode(stored, &[codec], flat.len());
            assert!(found.as_ref() == Ok(&flat), "{codec:?} with compressor {compressor}");
        }
    }
}

/// One large chunk would otherwise hold the memory until the picture is closed.
#[test]
fn large_buffers_are_given_back() {
    const BLOCKS: usize = LARGEST_KEPT / (128 << 10) + 1;
    const LARGE: usize = BLOCKS * (128 << 10);
    let mut decoder = Decoder::default();
    let stream = zstd_frame(&[(1, 128 << 10, &[0][..]); BLOCKS]);
    let chunk = blosc(4 << 5 | 0x10 | 1, 2, [LARGE, LARGE], &[0], &[&stream]);
    assert!(decoder.decode(&chunk, &[Codec::Blosc], LARGE).unwrap() == vec![0; LARGE]);
    assert_eq!(decoder.memory.block.capacity(), 0);
    // Zeros are no gzip file, but the buffer for them is needed all the same.
    let error = decoder.decode(&stream, &[Codec::Zstd, Codec::Gzip], LARGE).unwrap_err();
    assert_eq!((error, decoder.between.len()), (DecodeError::Damaged("gzip"), 0));

    let small = self::chunk("blosc in gzip");
    assert_eq!(small.complaint(&decoder.decode(small.stored, &small.codecs, 2560)), None);
    assert_eq!((decoder.between.len(), decoder.memory.block.len()), (1, 2560), "others are kept");
}

#[test]
fn a_chunk_that_was_not_compressed_is_copied() {
    let mut decoder = Decoder::default();
    assert_eq!(decoder.decode(b"content", &[], 7), Ok(b"content".to_vec()));
    let size = DecodeError::Size { expected: 8, found: 7 };
    assert_eq!(decoder.decode(b"content", &[], 8), Err(size));
}

/// 150 kB from 2 kB, where the metadata leaves room for a few hundred.
#[test]
fn the_inside_of_a_chain_cannot_grow_without_limit() {
    let bomb = chunk("zlib slow, large");
    let mut decoder = Decoder::default();
    let chain = [Codec::Zlib, Codec::Lz4];
    assert_eq!(decoder.decode(bomb.stored, &chain, 300), Err(DecodeError::TooLarge));
    let reserved: usize = decoder.between.iter().map(Vec::len).sum();
    assert_eq!(reserved, largest_stored(300));
}

/// Noise makes streams longer than they were. A writer with little memory begins a block for
/// every 255 bytes, and has fixed codes in which the upper bytes take nine bits.
#[test]
fn the_inside_of_a_chain_may_be_as_large_as_writers_make_it() {
    let mut decoder = Decoder::default();
    let plain = vec![200; 300_000];
    let mut bits = Vec::new();
    let blocks = plain.chunks(255);
    let last = blocks.len() - 1;
    for (i, block) in blocks.enumerate() {
        bits.extend([i == last, true, false]);
        for &byte in block {
            let code = 0b1_1001_0000 + u32::from(byte - 144);
            bits.extend((0..9).rev().map(|bit| code >> bit & 1 == 1));
        }
        bits.extend([false; 7]);
    }
    let mut zlib = vec![0x78, 0x01];
    zlib.extend(
        bits.chunks(8)
            .map(|bits| bits.iter().rev().fold(0, |byte, &bit| byte << 1 | u8::from(bit))),
    );
    zlib.extend(blosc_decode::zlib::adler32(&plain).to_be_bytes());
    assert!(zlib.len() > plain.len() + plain.len() / 8 + 1024);
    let result = decoder.decode(&as_it_is(&zlib), &[Codec::Zstd, Codec::Zlib], plain.len());
    assert!(result == Ok(plain));

    // Headers can be longer than the content.
    let named = chunk("gzip, one byte");
    let (header, body) = named.stored.split_at(10);
    let mut gzip = [header, &[b'n'; 255], b"\0", body].concat();
    gzip[3] = 0x08;
    let result = decoder.decode(&as_it_is(&gzip), &[Codec::Zstd, Codec::Gzip], 1);
    assert_eq!(named.complaint(&result), None);
}

/// The content as one frame of Zstandard that is not compressed.
fn as_it_is(content: &[u8]) -> Vec<u8> {
    let blocks = content.chunks(128 << 10).map(|block| (0, block.len(), block));
    zstd_frame(&blocks.collect::<Vec<_>>())
}

/// A chunk of Blosc. The streams follow each other, and the position of a block counts from the
/// first one.
pub(crate) fn blosc(
    flags: u8,
    sample: u8,
    [size, block]: [usize; 2],
    positions: &[usize],
    streams: &[&[u8]],
) -> Vec<u8> {
    let word = |number: usize| u32::try_from(number).unwrap().to_le_bytes();
    let start = 16 + 4 * positions.len();
    let streams = streams.iter().flat_map(|stream| [&word(stream.len())[..], stream].concat());
    let streams: Vec<u8> = streams.collect();
    let mut chunk = vec![2, 1, flags, sample];
    chunk.extend([size, block, start + streams.len()].into_iter().flat_map(word));
    chunk.extend(positions.iter().flat_map(|position| word(start + position)));
    chunk.extend(streams);
    chunk
}

/// A stream may take long to read and yield little. If all blocks of a chunk share one, a
/// small file keeps the reader busy for minutes.
#[test]
fn every_block_has_streams_of_its_own() {
    let mut decoder = Decoder::default();
    let mut decode = |positions: &[usize], streams: &[&[u8]]| {
        let chunk = blosc(1 << 5 | 0x10, 1, [32 * positions.len(), 32], positions, streams);
        decoder.decode(&chunk, &[Codec::Blosc], 32 * positions.len())
    };
    let sevens = &b"\x1f\x07\x01\0\x07\x50\x07\x07\x07\x07\x07"[..];
    for stream in [sevens, &[7; 32]] {
        let next = 4 + stream.len();
        assert_eq!(decode(&[0, next], &[stream, stream]), Ok(vec![7; 64]));
        assert_eq!(decode(&[next, 0], &[stream, stream]), Ok(vec![7; 64]), "in any order");
        let damaged = Err(DecodeError::Damaged("Blosc"));
        assert_eq!(decode(&[0, 0], &[stream]), damaged, "both blocks have the same stream");
        assert_eq!(decode(&[0, 0, next, 2 * next], &[stream; 3]), damaged, "two of four");
    }
}

/// Not even one block has a stream that is longer than itself: c-blosc would have stored it as
/// it is.
#[test]
fn many_blocks_cannot_share_one_long_stream() {
    const BLOCK: usize = 32;
    let mut stream = vec![0x78, 0x01];
    for _ in 0..1000 {
        stream.extend([0, 0, 0, 0xff, 0xff]); // nothing, and more to come
    }
    stream.extend([1, 32, 0, 223, 0xff]); // the last 32 bytes, as they are
    stream.extend([7; BLOCK]);
    stream.extend(blosc_decode::zlib::adler32(&[7; BLOCK]).to_be_bytes());
    let mut decoder = Decoder::default();
    let alone = decoder.decode(&stream, &[Codec::Zlib], BLOCK);
    assert_eq!(alone, Ok(vec![7; BLOCK]), "nothing is wrong with the stream");

    for blocks in [1000, 1] {
        let chunk = blosc(3 << 5, 1, [blocks * BLOCK, BLOCK], &vec![0; blocks], &[&stream]);
        let result = decoder.decode(&chunk, &[Codec::Blosc], blocks * BLOCK);
        assert_eq!(result, Err(DecodeError::Damaged("Blosc")), "{blocks} blocks");
    }
}

/// Changes a chunk of Blosc before it is decoded.
fn blosc_with(name: &str, change: impl Fn(&mut Vec<u8>)) -> Result<Vec<u8>, DecodeError> {
    let chunk = chunk(name);
    let mut stored = chunk.stored.to_vec();
    change(&mut stored);
    chunk.decode(&stored)
}

#[test]
fn blosc_says_what_it_cannot_read() {
    let with = |place: usize, change: fn(u8) -> u8| {
        blosc_with("blosc lz4 shuffle 1 size 2", |stored| stored[place] = change(stored[place]))
    };
    let snappy = with(2, |flags| flags & 0x1f | 2 << 5);
    assert_eq!(snappy.unwrap_err().to_string(), "Blosc with snappy is not supported");
    for newer in [with(0, |_| 3), with(0, |_| 4), with(0, |_| 5)] {
        assert_eq!(newer.unwrap_err().to_string(), "Blosc 2 is not supported");
    }
}

#[test]
fn a_blosc_header_has_to_make_sense() {
    let damaged = Err(DecodeError::Damaged("Blosc"));
    let with = |change: fn(&mut Vec<u8>)| blosc_with("blosc lz4 shuffle 1 size 2", change);
    assert_eq!(with(|stored| stored[0] = 1), damaged, "an old version");
    for compressor in ["blosclz", "lz4", "zlib", "zstd"] {
        let name = format!("blosc {compressor} shuffle 1 size 2");
        assert_eq!(blosc_with(&name, |stored| stored[1] = 2), damaged, "a new {compressor}");
    }
    assert_eq!(with(|stored| stored[2] |= 0x08), damaged, "an unknown flag");
    assert_eq!(with(|stored| stored[2] |= 7 << 5), damaged, "an unknown compressor");
    assert_eq!(with(|stored| stored[3] = 0), damaged, "samples without bytes");
    assert_eq!(with(|stored| stored.push(0)), damaged, "something behind the end");

    // One block of 2560 bytes.
    let set = |place: usize, number: u32| {
        blosc_with("blosc flat", |stored| {
            stored[place..place + 4].copy_from_slice(&number.to_le_bytes());
        })
    };
    assert_eq!(set(4, u32::MAX), Err(DecodeError::TooLarge));
    assert_eq!(set(8, 0), damaged, "blocks without bytes");
    assert_eq!(set(8, 2561), damaged, "a block that is larger than the chunk");
    assert_eq!(set(8, u32::MAX), damaged);
    assert_eq!(set(12, 100), damaged, "a stored size that is not true");
    assert_eq!(set(16, u32::MAX), damaged, "a block that starts outside");

    // Otherwise the last byte would be whatever was there before.
    let odd = blosc(1 << 5 | 1, 2, [257, 257], &[0], &[&[7; 128], &[7; 128]]);
    let result = Decoder::default().decode(&odd, &[Codec::Blosc], 257);
    assert_eq!(result, damaged, "a block that is split and has half a sample at the end");
}

/// c-blosc writes the flag for bytes whenever it is asked to. If a sample has only one, it does
/// nothing about it.
#[test]
fn a_shuffle_of_single_bytes_does_not_hide_that_of_their_bits() {
    let chunk = chunk("blosc lz4 shuffle 2 size 1");
    let mut stored = chunk.stored.to_vec();
    stored[2] |= 0x01;
    assert_eq!(chunk.complaint(&chunk.decode(&stored)), None);
}

#[test]
fn a_blosc_chunk_that_is_not_compressed_has_nothing_else_in_it() {
    let with_length = |change: i32| {
        blosc_with("blosc noise", |stored| {
            let length = stored.len().checked_add_signed(change.try_into().unwrap()).unwrap();
            stored.resize(length, 0);
            stored[12..16].copy_from_slice(&u32::try_from(length).unwrap().to_le_bytes());
        })
    };
    assert!(with_length(0).is_ok());
    assert_eq!(with_length(1), Err(DecodeError::Damaged("Blosc")));
    assert_eq!(with_length(-1), Err(DecodeError::Damaged("Blosc")));
}

/// The flag for blocks that are not split came later. Until then, the size of the samples and
/// of the block had to tell.
#[test]
fn old_writers_did_not_say_whether_they_split() {
    const NOT_SPLIT: u8 = 0x10;
    for (shuffle, size, length) in [(1, 8, 1016), (1, 17, 2500), (2, 255, 2500)] {
        let chunk = chunk(&format!("blosc lz4 shuffle {shuffle} size {size} in {length}"));
        let mut stored = chunk.stored.to_vec();
        assert!(stored[2] & NOT_SPLIT != 0);
        stored[2] &= !NOT_SPLIT;
        assert_eq!(chunk.complaint(&chunk.decode(&stored)), None);
    }
}

/// Decodes some bytes of a chunk of Blosc from the blocks that hold them, and nothing else.
fn from_blocks(table: &Table, stored: &[u8], plain: &Range<usize>) -> Result<Vec<u8>, DecodeError> {
    let blocks = table.blocks(plain);
    let content = blocks.numbers.clone().map(|number| {
        let Range { start, end } = table.place(number);
        stored.get(start as usize..end as usize).unwrap_or_default()
    });
    let alone = table.chunk(&blocks, content)?;
    let found = Decoder::default().decode(&alone, &[Codec::Blosc], blocks.size)?;
    Ok(found[blocks.wanted].to_vec())
}

fn table(start: &[u8], size: usize) -> Table {
    match Table::read(start, size).unwrap() {
        Start::Table(table) => table,
        Start::Unfinished { block } => panic!("the table goes on, with blocks of {block} bytes"),
    }
}

#[test]
fn some_blocks_of_a_chunk_are_a_chunk() {
    let mut dice = Dice(1);
    let mut has_many = 0;
    for chunk in CHUNKS.iter().filter(|chunk| chunk.codecs == [Codec::Blosc]) {
        let size = chunk.plain.len();
        let block = table(chunk.stored, size).block();
        // The beginning is enough to know where everything is.
        let bytes = usize::try_from(Table::bytes(size as u64, block as u64)).unwrap();
        let table = table(&chunk.stored[..bytes], size);
        assert_eq!(table.stored(), chunk.stored.len());
        let is_compressed = chunk.stored[2] & 0x02 == 0;
        if is_compressed {
            let start = Table::read(&chunk.stored[..bytes - 1], size);
            assert!(matches!(start, Ok(Start::Unfinished { block: b }) if b == block), "{start:?}");
        }

        has_many += usize::from(size > block);
        let blocks = (0..size).step_by(block).map(|start| start..size.min(start + block));
        let some = (0..20).map(|_| {
            let ends = [below(&mut dice, size), below(&mut dice, size)];
            ends[0].min(ends[1])..ends[0].max(ends[1]) + 1
        });
        for plain in blocks.chain(some) {
            let found = from_blocks(&table, chunk.stored, &plain).unwrap();
            assert!(found == chunk.plain[plain.clone()], "{}, {plain:?}", chunk.name);
        }
    }
    assert!(has_many > 20, "{has_many}");
}

/// A writer with several threads stores the blocks in the order in which they are done.
#[test]
fn blocks_are_found_in_any_order() {
    // The third, the first, the last, which is shorter, and the second.
    let streams: [&[u8]; 4] = [&[2; 32], &[0; 32], &[3; 24], &[1; 32]];
    let chunk = blosc(1 << 5 | 0x10, 1, [120, 32], &[36, 100, 0, 72], &streams);
    let plain = Decoder::default().decode(&chunk, &[Codec::Blosc], 120).unwrap();
    let table = table(&chunk, 120);
    for start in 0..120 {
        for end in start + 1..=120 {
            assert_eq!(from_blocks(&table, &chunk, &(start..end)), Ok(plain[start..end].to_vec()));
        }
    }
    let blocks = table.blocks(&(40..100));
    assert_eq!(blocks, Blocks { numbers: 1..4, size: 88, wanted: 8..68 });
}

/// It says what to fetch, so nothing may be left to find out when the bytes are here.
#[test]
fn a_table_has_to_make_sense() {
    let damaged = Some(DecodeError::Damaged("Blosc"));
    let chunk = |positions: &[usize]| {
        blosc(1 << 5 | 0x10, 1, [96, 32], positions, &[&[1; 32], &[2; 32], &[3; 32]])
    };
    let read = |positions: &[usize]| Table::read(&chunk(positions), 96).err();
    assert_eq!(read(&[0, 36, 72]), None);
    assert_eq!(read(&[72, 0, 36]), None);
    assert_eq!(read(&[0, 36, 36]), damaged, "two blocks at one place");
    assert_eq!(read(&[0, 36, 108]), damaged, "a block behind the end");
    let mut inside = chunk(&[0, 36, 72]);
    inside[16..20].copy_from_slice(&24_u32.to_le_bytes());
    assert_eq!(Table::read(&inside, 96).err(), damaged, "a block in the table");
    let other = Table::read(&chunk(&[0, 36, 72]), 97).err();
    assert_eq!(other, Some(DecodeError::Size { expected: 97, found: 96 }));

    let noise = self::chunk("blosc noise");
    let mut longer = noise.stored.to_vec();
    longer.push(0);
    let length = u32::try_from(longer.len()).unwrap();
    longer[12..16].copy_from_slice(&length.to_le_bytes());
    let size = noise.plain.len();
    assert_eq!(Table::read(&longer, size).err(), damaged, "something behind plain content");
    for bytes in [0, 15] {
        assert_eq!(Table::read(&noise.stored[..bytes], size).err(), damaged, "no header");
    }
}

/// Otherwise the end would be zeros, or whatever an earlier chunk has left there.
#[test]
fn content_that_is_too_short_is_damaged() {
    let mut decoder = Decoder::default();
    let content = b"\x50short"; // five bytes as they are
    let lz4 = [&32_u32.to_le_bytes()[..], content].concat();
    assert_eq!(decoder.decode(&lz4, &[Codec::Lz4], 32), Err(DecodeError::Damaged("LZ4")));
    for shuffle in [0, 1, 4] {
        let blosc = blosc(1 << 5 | 0x10 | shuffle, 2, [32, 32], &[0], &[content]);
        let result = decoder.decode(&blosc, &[Codec::Blosc], 32);
        assert_eq!(result, Err(DecodeError::Damaged("Blosc")));
    }
}

#[test]
fn a_zstandard_window_costs_nothing() {
    let chunk = chunk("zstd without a size");
    let with = |window: u8| {
        let mut stored = chunk.stored.to_vec();
        stored[5] = window;
        chunk.decode(&stored)
    };
    assert_eq!(chunk.complaint(&with(0xaf)), None, "almost 4 GiB, the most that zstd accepts");
    assert_eq!(with(0xb0), Err(DecodeError::Damaged("Zstandard")), "4 GiB");
}

#[test]
fn a_gzip_header_may_have_every_field() {
    let chunk = chunk("gzip slow");
    let (header, body) = chunk.stored.split_at(10);
    let with = |flags: u8, fields: &[u8], checksum: Option<u16>| {
        let mut stored = [header, fields].concat();
        stored[3] = flags;
        let right = crc32fast::hash(&stored).to_le_bytes();
        if flags & 2 != 0 {
            stored.extend(checksum.map_or([right[0], right[1]], u16::to_le_bytes));
        }
        stored.extend(body);
        chunk.decode(&stored)
    };
    let all = b"\x03\x00abcname\0comment\0";
    assert_eq!(chunk.complaint(&with(0x04 | 0x08 | 0x10 | 0x02, all, None)), None);
    assert_eq!(chunk.complaint(&with(0x01, b"", None)), None, "only a hint that this is text");
    assert_eq!(chunk.complaint(&with(0x10, b"comment\0", None)), None);

    let damaged = Err(DecodeError::Damaged("gzip"));
    assert_eq!(with(0x02, b"", Some(0xdead)), damaged, "a wrong checksum of the header");
    assert_eq!(with(0x20, b"", None), damaged, "a field that nobody knows");
    assert_eq!(with(0x04, b"\xff\xff", None), damaged, "a field without an end");
    for (place, value) in [(0, 0x1e), (1, 0x8a), (2, 7), (chunk.stored.len() - 4, 1)] {
        let mut stored = chunk.stored.to_vec();
        stored[place] = value;
        assert_eq!(chunk.decode(&stored), damaged, "byte {place}");
    }
}

#[test]
fn only_zeros_may_follow_a_gzip_file() {
    let chunk = chunk("gzip slow");
    let with = |end: &[u8]| chunk.decode(&[chunk.stored, end].concat());
    assert_eq!(chunk.complaint(&with(&[0; 3])), None);
    assert_eq!(with(b"\0\0junk"), Err(DecodeError::Damaged("gzip")));
}

#[test]
fn zlib_is_read_as_generously_as_zlib_does() {
    let chunk = chunk("zlib slow");
    let with =
        |header: [u8; 2], end: &[u8]| chunk.decode(&[&header, &chunk.stored[2..], end].concat());
    // Matches reach further back than 512 bytes.
    assert_eq!(chunk.complaint(&with([0x18, 0x19], b"")), None, "a window of 512 bytes");
    assert_eq!(chunk.complaint(&with([0x78, 0x01], b"junk")), None, "bytes behind the end");

    let damaged = Err(DecodeError::Damaged("zlib"));
    assert_eq!(with([0x78, 0x02], b""), damaged, "a header that does not add up");
    assert_eq!(with([0x77, 0x09], b""), damaged, "another method");
    assert_eq!(with([0x88, 0x1c], b""), damaged, "a window of 64 kB");
}

#[test]
fn a_dictionary_is_not_supported() {
    let mut decoder = Decoder::default();
    let zlib = [0x78, 0x20, 0, 0, 0, 1, 3, 0];
    let error = decoder.decode(&zlib, &[Codec::Zlib], 10).unwrap_err();
    assert_eq!(error.to_string(), "zlib with a dictionary is not supported");
    let zstd = [0x28, 0xb5, 0x2f, 0xfd, 0x21, 7, 0, 1, 0, 0];
    let error = decoder.decode(&zstd, &[Codec::Zstd], 10).unwrap_err();
    assert_eq!(error.to_string(), "Zstandard with a dictionary is not supported");
}

fn below(dice: &mut Dice, end: usize) -> usize {
    usize::try_from(dice.below(end as u64)).unwrap()
}

/// Damages a chunk, as a bad disk, a lost connection or an attacker would.
fn damage(stored: &mut Vec<u8>, dice: &mut Dice) {
    // Lengths and positions are mostly in front.
    let end = if dice.chance(0.5) { stored.len().min(64) } else { stored.len() };
    match dice.below(4) {
        0 => {
            for _ in 0..dice.between(1, 4) {
                if let Some(byte) = stored.get_mut(below(dice, end)) {
                    *byte ^= 1 << dice.below(8);
                }
            }
        }
        1 => {
            let edges = [0, 1, 15, 16, 127, 128, 255, 256, 0xffff, 0x7fff_ffff, u32::MAX];
            let edge = dice.pick(&edges).to_le_bytes();
            for (slot, byte) in stored.iter_mut().skip(below(dice, end)).zip(edge) {
                *slot = byte;
            }
        }
        2 => stored.truncate(below(dice, end)),
        _ => {
            // Goes on like another chunk.
            let other = CHUNKS[below(dice, CHUNKS.len())].stored;
            stored.truncate(below(dice, end));
            stored.extend(&other[below(dice, other.len())..]);
        }
    }
}

proptest! {
    // The variable `PROPTEST_CASES`, which is 256 if it is not set, makes them more thorough.
    #![proptest_config({
        let usual = ProptestConfig::default();
        ProptestConfig { cases: 16 * usual.cases, ..usual }
    })]

    /// Whatever happens to a chunk, there is an answer: no panic, no overflow, no endless
    /// loop, and never more bytes than announced.
    #[test]
    fn damaged_chunks_do_no_harm(seed: u64) {
        let mut dice = Dice(seed);
        let chunk = &CHUNKS[below(&mut dice, CHUNKS.len())];
        let mut stored = chunk.stored.to_vec();
        for _ in 0..dice.between(1, 3) {
            damage(&mut stored, &mut dice);
        }
        // Blosc notices at once when its length is not right. Look further.
        if chunk.codecs == [Codec::Blosc] && dice.chance(0.8) && stored.len() >= 16 {
            let length = u32::try_from(stored.len()).unwrap();
            stored[12..16].copy_from_slice(&length.to_le_bytes());
        }
        if let Ok(found) = chunk.decode(&stored) {
            prop_assert_eq!(found.len(), chunk.plain.len());
        }
        if chunk.codecs == [Codec::Blosc]
            && let Ok(Start::Table(table)) = Table::read(&stored, chunk.plain.len())
        {
            let start = below(&mut dice, chunk.plain.len());
            let plain = start..start + 1 + below(&mut dice, chunk.plain.len() - start);
            if let Ok(found) = from_blocks(&table, &stored, &plain) {
                prop_assert_eq!(found.len(), plain.len());
            }
        }
    }

    #[test]
    fn garbage_does_no_harm(bytes in prop::collection::vec(any::<u8>(), 0..200), size in 0_usize..500) {
        for codec in COMPRESSORS.into_iter().chain([Codec::Crc32c]) {
            if let Ok(found) = Decoder::default().decode(&bytes, &[codec], size) {
                prop_assert_eq!(found.len(), size);
            }
        }
    }
}
