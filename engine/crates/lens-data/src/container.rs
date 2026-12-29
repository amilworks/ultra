//! Large chunks are read in pieces.
//!
//! Some files keep dozens of slices or time points in one chunk, and a single slice would need
//! all of them. But Blosc, which most of these files use, cuts a chunk into blocks and
//! compresses each of them alone, and a table at the beginning says where they are. So such a
//! chunk is a container that can be read like a shard: first the table, then only the blocks
//! that hold what somebody looks at.
//!
//! Whether that pays is decided here, when a file is opened. From then on the pieces are the
//! chunks of the file for everybody else. `docs/adr/0016-pieces-of-chunks.md` has the
//! measurements behind the numbers.

use std::ops::Range;

use serde_json::Value;

use crate::{codec::Table, zarr::ArrayMeta};

/// Which chunks are read in pieces, and how large these are. In plain bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cut {
    /// It takes longer to ask for the table of a smaller chunk than to fetch all of it.
    pub(crate) chunk: u64,
    /// No piece is smaller. Well-made files have chunks of this size.
    pub(crate) piece: u64,
}

impl Cut {
    pub(crate) const USUAL: Self = Self { chunk: 2 << 20, piece: 256 << 10 };
    /// Of two pieces, one would be half of the chunk, and then all of it is read anyway.
    const PIECES: u64 = 3;

    /// The samples of a piece along each dimension, or `None` if the chunks of an array are
    /// better read as a whole. `is_in_plane` says which dimensions a picture has: these are
    /// not cut.
    pub(crate) fn pieces(
        self,
        meta: &ArrayMeta,
        is_in_plane: impl Fn(usize) -> bool,
    ) -> Option<Vec<u64>> {
        let least = meta.block?.max(self.piece);
        let whole = meta.chunk_bytes();
        if whole < self.chunk || !meta.order.is_sorted() {
            return None;
        }
        // A piece is one run of plain bytes. So it has a single sample along the slowest
        // dimensions, some along the next one, and all that there are along the others.
        let sizes = meta.object.iter().zip(&meta.shape).enumerate();
        let outer = sizes.take_while(|(d, (chunk, _))| **chunk == 1 || !is_in_plane(*d));
        let outer: Vec<(u64, u64)> =
            outer.map(|(_, (chunk, samples))| (*chunk, *samples)).collect();
        let mut piece = meta.object.clone();
        let mut bytes = whole / outer.iter().map(|(chunk, _)| chunk).product::<u64>();
        for (size, (chunk, samples)) in piece.iter_mut().zip(outer).rev() {
            // Pieces of neighbouring chunks have to form one grid.
            let fits = |count: &u64| samples <= chunk || chunk.is_multiple_of(*count);
            // Once there are enough bytes, that is one.
            *size = (least.div_ceil(bytes)..chunk).find(fits).unwrap_or(chunk);
            bytes *= *size;
        }
        (whole / bytes >= Self::PIECES).then_some(piece)
    }
}

/// The plain bytes of a container that are the piece at this place.
pub(crate) fn plain_bytes(meta: &ArrayMeta, mut place: usize) -> Range<usize> {
    let sample = meta.data_type.size();
    let (mut start, mut step, mut length) = (0, sample, sample);
    for (&container, &piece) in meta.object.iter().zip(meta.chunk()).rev() {
        let [container, piece] =
            [container, piece].map(|size| usize::try_from(size).unwrap_or(usize::MAX));
        let count = container.div_ceil(piece);
        let first = place % count * piece;
        place /= count;
        start += first * step;
        step *= container;
        length *= piece.min(container - first);
    }
    start..start + length
}

/// Whether pieces can be read from a container with such blocks, all sizes in plain bytes. If
/// not, the table would be almost as long as the content, or every piece would bring many
/// others along.
pub(crate) fn can_be_cut(block: u64, piece: u64) -> bool {
    (32..=4 * piece).contains(&block)
}

/// How much of a container has to be read to know where its blocks are, if these have so many
/// plain bytes.
pub(crate) fn table_bytes(meta: &ArrayMeta, block: u64) -> u64 {
    // Every version of c-blosc chooses larger blocks for large chunks, unless it is told to
    // write fast. To read a little too much costs nothing.
    Table::bytes(meta.object_bytes(), block.clamp(1, 16 << 10))
}

/// The plain bytes that c-blosc 1 puts into a block of a large chunk: what the settings say, or
/// what `compute_blocksize` in its source chooses. Only speed depends on whether this is right:
/// the table has the truth.
pub(crate) fn likely_block<'a>(
    setting: impl Fn(&str) -> Option<&'a Value>,
    sample_bytes: usize,
) -> u64 {
    let number = |key, otherwise| setting(key).and_then(Value::as_u64).unwrap_or(otherwise);
    let stated = number("blocksize", 0);
    if stated > 0 {
        return stated.max(128);
    }
    // What is left out is what `numcodecs` does then.
    let compressor = setting("cname").and_then(Value::as_str).unwrap_or("lz4");
    let is_thorough = matches!(compressor, "lz4hc" | "zlib" | "zstd");
    let first: u64 = if is_thorough { 64 << 10 } else { 32 << 10 };
    let level = number("clevel", 5);
    let block = match level {
        0 => first / 4,
        1 => first / 2,
        2 => first,
        3 => first * 2,
        4 | 5 => first * 4,
        9 if is_thorough => first * 16,
        _ => first * 8,
    };
    let sample = number("typesize", sample_bytes as u64);
    if level > 0 && compressor != "zstd" && sample <= 16 {
        // Each byte of a sample gets a stream of its own, so that there is more to compress.
        block.min(256 << 10).saturating_mul(sample).clamp(64 << 10, 1 << 20)
    } else {
        block
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::zarr::Division;

    /// With `numcodecs` 0.16.5, which has c-blosc 1.21.7, for chunks of 5 MiB.
    #[test]
    fn blocks_have_the_size_that_the_library_gives_them() {
        const KIB: u64 = 1 << 10;
        for (compressor, level, blocks) in [
            ("blosclz", 1, [64, 64, 64]),
            ("blosclz", 5, [128, 256, 512]),
            ("lz4", 1, [64, 64, 64]),
            ("lz4", 3, [64, 128, 256]),
            ("lz4", 5, [128, 256, 512]),
            ("lz4", 9, [256, 512, 1024]),
            ("lz4hc", 3, [128, 256, 512]),
            ("lz4hc", 5, [256, 512, 1024]),
            ("zlib", 1, [64, 64, 128]),
            ("zlib", 5, [256, 512, 1024]),
            ("zstd", 1, [32, 32, 32]),
            ("zstd", 3, [128, 128, 128]),
            ("zstd", 5, [256, 256, 256]),
            ("zstd", 9, [1024, 1024, 1024]),
        ] {
            let settings = json!({"cname": compressor, "clevel": level, "blocksize": 0});
            let found = [1, 2, 4].map(|sample| likely_block(|key| settings.get(key), sample));
            assert_eq!(found, blocks.map(|block| block * KIB), "{compressor}, level {level}");
        }
        let nothing = |_: &str| None;
        assert_eq!(likely_block(nothing, 2), 256 * KIB, "the same as lz4 with level 5");
        let stated = json!({"cname": "lz4", "clevel": 5, "blocksize": 12345, "typesize": 2});
        assert_eq!(likely_block(|key| stated.get(key), 2), 12345);
    }

    /// The dimensions of the arrays are t, c, z, y and x, and samples have two bytes.
    fn array(shape: [u64; 5], chunk: [u64; 5], compressor: &Value) -> ArrayMeta {
        let array = ArrayMeta::parse(&json!({
            "zarr_format": 2, "shape": shape, "chunks": chunk, "dtype": "<u2",
            "compressor": compressor, "fill_value": 0, "filters": null, "order": "C",
        }));
        array.unwrap()
    }

    fn pieces(shape: [u64; 5], chunk: [u64; 5], compressor: &Value) -> Option<Vec<u64>> {
        Cut::USUAL.pieces(&array(shape, chunk, compressor), |dimension| dimension > 2)
    }

    #[test]
    fn only_large_chunks_of_blosc_are_read_in_pieces() {
        let lz4 = json!({"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1});
        let of = |shape, chunk| pieces(shape, chunk, &lz4);
        // A slice of a tile has 128 KiB, a block 256 KiB.
        let many = [1, 1, 100, 1000, 1000];
        assert_eq!(of(many, [1, 1, 16, 256, 256]), Some(vec![1, 1, 2, 256, 256]));
        assert_eq!(of(many, [1, 1, 15, 256, 256]), None, "less than 2 MiB");
        assert_eq!(of(many, [1, 1, 64, 128, 128]), Some(vec![1, 1, 8, 128, 128]));
        assert_eq!(of(many, [1, 1, 1, 1000, 1000]), None, "a slice is not cut");
        assert_eq!(of(many, [1, 1, 3, 1000, 1000]), Some(vec![1, 1, 1, 1000, 1000]));
        assert_eq!(of(many, [1, 1, 2, 1000, 1000]), None, "one of two is half of it");
        // Channels and time points are cut as well, and only the last cut is not down to one.
        assert_eq!(of([9, 4, 100, 500, 500], [1, 4, 16, 256, 256]), Some(vec![1, 1, 2, 256, 256]));
        assert_eq!(of([60, 1, 1, 624, 924], [15, 1, 1, 624, 924]), Some(vec![1, 1, 1, 624, 924]));
        assert_eq!(of([90, 4, 1, 256, 256], [30, 4, 1, 256, 256]), Some(vec![1, 2, 1, 256, 256]));
        assert_eq!(of([90, 1, 9, 256, 128], [45, 1, 1, 256, 128]), Some(vec![5, 1, 1, 256, 128]));

        for other in [json!({"id": "zstd"}), Value::Null] {
            assert_eq!(pieces(many, [1, 1, 16, 256, 256], &other), None);
        }
        let large = json!({"id": "blosc", "cname": "zstd", "clevel": 9, "blocksize": 0});
        assert_eq!(pieces(many, [1, 1, 16, 256, 256], &large), None, "two blocks");
        assert_eq!(pieces(many, [1, 1, 32, 256, 256], &large), Some(vec![1, 1, 8, 256, 256]));
    }

    /// 61 time points can only be divided evenly into single ones. But if there is no second
    /// chunk whose pieces would have to follow, the last piece may be shorter.
    #[test]
    fn pieces_of_a_single_chunk_need_not_be_even() {
        let zstd = json!({"id": "blosc", "cname": "zstd", "clevel": 3, "shuffle": 2});
        let of = |times| pieces([times, 1, 1, 156, 231], [61, 1, 1, 156, 231], &zstd);
        assert_eq!(of(61), Some(vec![4, 1, 1, 156, 231]));
        assert_eq!(of(62), None, "whole chunks rather than time points of 72 KB");
    }

    #[test]
    fn the_pieces_of_a_chunk_are_all_of_its_bytes_one_after_the_other() {
        for (chunk, piece) in [
            ([61, 1, 1, 156, 231], [4, 1, 1, 156, 231]),
            ([2, 3, 5, 100, 100], [1, 1, 2, 100, 100]),
        ] {
            let mut array = array(chunk, chunk, &json!({"id": "blosc"}));
            array.division = Division::Container(piece.to_vec());
            let count: u64 =
                chunk.iter().zip(piece).map(|(all, some)| all.div_ceil(some)).product();
            let mut end = 0;
            for place in 0..usize::try_from(count).unwrap() {
                let bytes = plain_bytes(&array, place);
                assert_eq!(bytes.start, end);
                end = bytes.end;
            }
            assert_eq!(end as u64, array.object_bytes());
        }
    }

    #[test]
    fn an_order_in_which_slices_are_scattered_is_left_alone() {
        let mut json = json!({
            "zarr_format": 2, "shape": [100, 512, 512], "chunks": [32, 512, 512], "dtype": "<u2",
            "compressor": {"id": "blosc"}, "fill_value": 0, "filters": null, "order": "C",
        });
        let pieces = |json: &Value| {
            Cut::USUAL.pieces(&ArrayMeta::parse(json).unwrap(), |dimension| dimension > 0)
        };
        assert_eq!(pieces(&json), Some(vec![1, 512, 512]));
        json["order"] = json!("F");
        assert_eq!(pieces(&json), None);
    }
}
