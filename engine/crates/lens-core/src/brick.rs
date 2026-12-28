//! Bricks, the unit the GPU cache holds, and blocks, the unit that is loaded.
//!
//! A **brick** is a box of samples of one channel, one time point and one level.
//! Its edge lengths are powers of two, so a shader finds a sample with shifts and
//! masks. A **block** is a box of whole bricks that lines up with the chunks of
//! the file, so that no chunk is fetched for one brick and thrown away.

use glam::UVec3;
use serde::{Deserialize, Serialize};

use crate::{VoxelType, cells, geometry::Axis, num, source::ChunkShape};

/// The size of a brick, as powers of two, and the order of its samples in memory.
///
/// A source can be cut in several ways at once: into slices across each axis and into
/// cubes. A brick is named by its shape and its [`BrickKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BrickShape {
    /// Exponents of the edge lengths along x, y and z.
    log2: [u8; 3],
    /// The axis that varies slowest in memory.
    last: Axis,
}

impl BrickShape {
    /// 64³, for volumes.
    pub const CUBE: Self = Self { log2: [6, 6, 6], last: Axis::Z };

    /// 256 × 256 samples of one slice across an axis. The slice's own axes come first in
    /// memory, so slices across all three axes have the same form there.
    #[must_use]
    pub const fn planar(normal: Axis) -> Self {
        let log2 = match normal {
            Axis::X => [0, 8, 8],
            Axis::Y => [8, 0, 8],
            Axis::Z => [8, 8, 0],
        };
        Self { log2, last: normal }
    }

    /// A brick with edges `2^x`, `2^y` and `2^z`, each at most 2^11, stored x first.
    #[must_use]
    pub const fn from_log2(x: u8, y: u8, z: u8) -> Option<Self> {
        if x > 11 || y > 11 || z > 11 {
            return None;
        }
        Some(Self { log2: [x, y, z], last: Axis::Z })
    }

    /// The axes in the order of memory, fastest first.
    #[must_use]
    pub const fn order(self) -> [Axis; 3] {
        let [a, b] = self.last.others();
        [a, b, self.last]
    }

    /// Whether a brick is one sample thick along its last axis.
    #[must_use]
    pub fn is_planar(self) -> bool {
        self.log2()[self.last.index()] == 0
    }

    /// The axis across a slice. `None` for a brick that is thicker.
    #[must_use]
    pub fn normal(self) -> Option<Axis> {
        self.is_planar().then_some(self.last)
    }

    /// The edge lengths in the order of memory.
    #[must_use]
    pub fn stored_size(self) -> UVec3 {
        let size = self.size();
        UVec3::from_array(self.order().map(|axis| size[axis.index()]))
    }

    /// The exponents of the edge lengths.
    #[must_use]
    pub fn log2(self) -> UVec3 {
        let [x, y, z] = self.log2.map(u32::from);
        UVec3::new(x, y, z)
    }

    /// Samples per axis.
    #[must_use]
    pub fn size(self) -> UVec3 {
        let e = self.log2();
        UVec3::new(1 << e.x, 1 << e.y, 1 << e.z)
    }

    /// Samples in one brick.
    #[must_use]
    pub fn voxels(self) -> u64 {
        num::volume(self.size())
    }

    /// Bytes for the samples of one brick.
    #[must_use]
    pub fn sample_bytes(self, voxel: VoxelType) -> u64 {
        self.voxels() * voxel.size() as u64
    }

    /// Bytes for one brick in a block: its samples, then the ranges of its
    /// [cells].
    #[must_use]
    pub fn bytes(self, voxel: VoxelType) -> u64 {
        self.sample_bytes(voxel) + cells::bytes(self, voxel)
    }

    /// Bricks needed to cover a level of this size.
    #[must_use]
    pub fn grid(self, level_size: UVec3) -> UVec3 {
        let size = self.size();
        UVec3::new(
            level_size.x.div_ceil(size.x),
            level_size.y.div_ceil(size.y),
            level_size.z.div_ceil(size.z),
        )
    }
}

/// Names one brick of a source. The brick shape is known from the pool it is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BrickKey {
    /// Time point.
    pub time: u32,
    /// Channel, counted from 0 as the source stores them.
    pub channel: u32,
    /// Resolution level, 0 is the finest.
    pub level: u32,
    /// Position in the level's brick grid: x, y, z.
    pub coord: [u32; 3],
}

/// How many bricks, channels and time points are loaded in one go.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockShape {
    /// Bricks per axis.
    pub bricks: UVec3,
    /// Channels.
    pub channels: u32,
    /// Time points.
    pub times: u32,
}

/// Names one block of a source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BlockKey {
    /// Resolution level.
    pub level: u32,
    /// First time point divided by the block's time points.
    pub time: u32,
    /// First channel divided by the block's channels.
    pub channel: u32,
    /// Position in the level's block grid: x, y, z.
    pub coord: [u32; 3],
}

impl BlockShape {
    /// Slices of a chunk that one block of planar bricks holds at most. With more, all the
    /// slices of a layer of chunks would push each other out of memory. The chunk itself
    /// stays with the reader, which cuts the next slices from it.
    const MAX_SLICES: u32 = 8;

    /// Chooses the block for a brick shape and a chunk shape.
    ///
    /// Along each axis a block covers whole chunks where that is possible, and it
    /// always covers whole bricks. A block is then made smaller until its decoded
    /// size is at most `max_bytes`, but never smaller than one brick.
    #[must_use]
    pub fn choose(brick: BrickShape, chunk: ChunkShape, voxel_bytes: u64, max_bytes: u64) -> Self {
        let size = brick.size();
        let chunks = UVec3::new(chunk.x, chunk.y, chunk.z).max(UVec3::ONE);
        let mut shape = Self {
            bricks: UVec3::new(
                chunks.x.div_ceil(size.x),
                chunks.y.div_ceil(size.y),
                chunks.z.div_ceil(size.z),
            ),
            channels: chunk.c.max(1),
            times: chunk.t.max(1),
        };
        let [first, second, last] = brick.order().map(Axis::index);
        if brick.is_planar() {
            shape.bricks[last] = shape.bricks[last].min(Self::MAX_SLICES);
        }
        let brick_bytes = brick.voxels() * voxel_bytes;
        // Give up time points first, then channels, then space, slowest axis first.
        while shape.brick_count() * brick_bytes > max_bytes.max(brick_bytes) {
            let bricks = shape.bricks;
            if shape.times > 1 {
                shape.times = shape.times.div_ceil(2);
            } else if shape.channels > 1 {
                shape.channels = shape.channels.div_ceil(2);
            } else if bricks[last] > 1 {
                shape.bricks[last] = bricks[last].div_ceil(2);
            } else if bricks[second] >= bricks[first] {
                shape.bricks[second] = bricks[second].div_ceil(2);
            } else {
                shape.bricks[first] = bricks[first].div_ceil(2);
            }
        }
        shape
    }

    /// Bricks in one block, over all its channels and time points.
    #[must_use]
    pub fn brick_count(self) -> u64 {
        num::volume(self.bricks) * u64::from(self.channels) * u64::from(self.times)
    }

    /// The block that holds a brick.
    #[must_use]
    pub fn block_of(self, brick: BrickKey) -> BlockKey {
        let [x, y, z] = brick.coord;
        BlockKey {
            level: brick.level,
            time: brick.time / self.times,
            channel: brick.channel / self.channels,
            coord: [x / self.bricks.x, y / self.bricks.y, z / self.bricks.z],
        }
    }

    /// The bricks of a block that exist in a level with this brick grid, in the
    /// order a decoded block stores them: x fastest, then y, z, channel and time.
    pub fn bricks_of(
        self,
        block: BlockKey,
        grid: UVec3,
        channels: u32,
        times: u32,
    ) -> impl Iterator<Item = BrickKey> {
        let span = |index: u32, count: u32, limit: u32| {
            let first = index.saturating_mul(count).min(limit);
            first..first.saturating_add(count).min(limit)
        };
        let [bx, by, bz] = block.coord;
        let xs = span(bx, self.bricks.x, grid.x);
        let ys = span(by, self.bricks.y, grid.y);
        let zs = span(bz, self.bricks.z, grid.z);
        let cs = span(block.channel, self.channels, channels);
        let ts = span(block.time, self.times, times);
        let level = block.level;
        ts.flat_map(move |time| {
            let (xs, ys, zs) = (xs.clone(), ys.clone(), zs.clone());
            cs.clone().flat_map(move |channel| {
                let (xs, ys) = (xs.clone(), ys.clone());
                zs.clone().flat_map(move |z| {
                    let xs = xs.clone();
                    ys.clone().flat_map(move |y| {
                        xs.clone().map(move |x| BrickKey { time, channel, level, coord: [x, y, z] })
                    })
                })
            })
        })
    }
}

/// Asks for one block. The planner writes it, the data worker carries it out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockRequest {
    /// How the source is cut into bricks.
    pub brick: BrickShape,
    /// How the level is cut into blocks.
    pub shape: BlockShape,
    /// Which block.
    pub key: BlockKey,
}

/// What is known about the samples of one brick. Samples outside the level do not
/// count.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BrickStats {
    /// Smallest and largest code, or `None` when every sample is missing.
    pub range: Option<(f64, f64)>,
    /// Whether some samples are missing.
    pub has_missing: bool,
    /// Whether the file has no chunk for some of the samples. Its fill value then stands
    /// for them, which is no error, but worth a word next to the picture.
    pub absent: bool,
    /// Which eighths of a cube would be [stored](Self::is_stored) if they were bricks: the one at
    /// the first corner in the lowest bit, then along x, y and z. 0 for a flat brick.
    pub parts: u8,
}

impl BrickStats {
    /// The code all samples have, if there is only one and none is missing. Such a
    /// brick needs no memory.
    #[must_use]
    pub fn constant(&self) -> Option<f64> {
        let (low, high) = self.range?;
        (low >= high && !self.has_missing).then_some(low)
    }

    /// Whether a block carries the brick's samples: only if they differ.
    #[must_use]
    pub fn is_stored(&self) -> bool {
        self.range.is_some() && self.constant().is_none()
    }

    /// Three numbers, to travel between workers in a typed array. The last one has a bit each for
    /// `has_missing` and `absent`, and then `parts`.
    #[must_use]
    pub fn to_numbers(self) -> [f64; 3] {
        let flags = u16::from(self.has_missing) | u16::from(self.absent) << 1;
        let flags = f64::from(flags | u16::from(self.parts) << 2);
        self.range.map_or([1.0, 0.0, flags], |(low, high)| [low, high, flags])
    }

    /// Reads what [`to_numbers`](Self::to_numbers) wrote.
    #[must_use]
    pub fn from_numbers([low, high, flags]: [f64; 3]) -> Self {
        let flags = num::floor_i32(flags);
        Self {
            range: (low <= high).then_some((low, high)),
            has_missing: flags & 1 != 0,
            absent: flags & 2 != 0,
            parts: u8::try_from(flags >> 2 & 0xff).unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::BTreeSet;

    fn chunk(x: u32, y: u32, z: u32) -> ChunkShape {
        ChunkShape { x, y, z, c: 1, t: 1 }
    }

    const MIB: u64 = 1 << 20;

    #[test]
    fn stats_survive_the_journey_as_numbers() {
        for range in [None, Some((0.0, 0.0)), Some((-5.5, 7.0)), Some((0.0, 65535.0))] {
            for (has_missing, absent) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                for parts in [0, 0b1000_0001, 255] {
                    let stats = BrickStats { range, has_missing, absent, parts };
                    assert_eq!(BrickStats::from_numbers(stats.to_numbers()), stats);
                }
            }
        }
        let numbers = [f64::NAN, 1.0, 0.0];
        assert_eq!(BrickStats::from_numbers(numbers).range, None, "nonsense is no range");
    }

    #[test]
    fn a_chunk_that_is_a_brick_is_loaded_alone() {
        let shape = BlockShape::choose(BrickShape::CUBE, chunk(64, 64, 64), 2, 16 * MIB);
        assert_eq!(shape, BlockShape { bricks: UVec3::ONE, channels: 1, times: 1 });
    }

    #[test]
    fn larger_chunks_load_all_their_bricks() {
        let shape = BlockShape::choose(BrickShape::CUBE, chunk(128, 128, 64), 2, 16 * MIB);
        assert_eq!(shape.bricks, UVec3::new(2, 2, 1));
        let across_z = BrickShape::planar(Axis::Z);
        let planar = BlockShape::choose(across_z, chunk(1024, 512, 1), 2, 16 * MIB);
        assert_eq!(planar.bricks, UVec3::new(4, 2, 1));
    }

    #[test]
    fn a_block_of_slices_is_only_a_few_slices_deep() {
        let deep = chunk(256, 256, 32);
        let shape = |normal| BlockShape::choose(BrickShape::planar(normal), deep, 2, 16 * MIB);
        assert_eq!(shape(Axis::Z).bricks, UVec3::new(1, 1, 8));
        assert_eq!(shape(Axis::X).bricks, UVec3::new(8, 1, 1));
        let cubes = BlockShape::choose(BrickShape::CUBE, deep, 2, 16 * MIB);
        assert_eq!(cubes.bricks, UVec3::new(4, 4, 1));
    }

    #[test]
    fn slices_across_every_axis_have_the_same_form_in_memory() {
        for normal in Axis::ALL {
            let shape = BrickShape::planar(normal);
            assert_eq!(shape.stored_size(), UVec3::new(256, 256, 1));
            assert_eq!(shape.size()[normal.index()], 1);
            assert_eq!(shape.order()[2], normal);
            assert_eq!(shape.normal(), Some(normal));
        }
        let flat = BrickShape::from_log2(6, 6, 3).unwrap();
        assert_eq!((flat.stored_size(), flat.normal()), (UVec3::new(64, 64, 8), None));
    }

    #[test]
    fn planes_feed_a_cube_brick_in_one_block() {
        let shape = BlockShape::choose(BrickShape::CUBE, chunk(256, 256, 1), 2, 16 * MIB);
        assert_eq!(shape.bricks, UVec3::new(4, 4, 1));
    }

    #[test]
    fn huge_chunks_are_split_to_the_memory_limit() {
        let shape = BlockShape::choose(BrickShape::CUBE, chunk(2048, 2048, 1), 2, 16 * MIB);
        assert!(shape.brick_count() * BrickShape::CUBE.voxels() * 2 <= 16 * MIB);
        assert!(shape.bricks.x >= 4 && shape.bricks.y >= 4);
        let time_series = ChunkShape { x: 64, y: 64, z: 64, c: 1, t: 1200 };
        let shape = BlockShape::choose(BrickShape::CUBE, time_series, 4, 16 * MIB);
        assert!(shape.times <= 16 && shape.times > 1);
    }

    proptest! {
        /// Every brick belongs to exactly one block, and that block lists it.
        #[test]
        fn blocks_partition_the_bricks(
            gx in 1_u32..9, gy in 1_u32..9, gz in 1_u32..5, channels in 1_u32..5, times in 1_u32..5,
            bx in 1_u32..4, by in 1_u32..4, bz in 1_u32..3, bc in 1_u32..4, bt in 1_u32..3,
        ) {
            let shape = BlockShape { bricks: UVec3::new(bx, by, bz), channels: bc, times: bt };
            let grid = UVec3::new(gx, gy, gz);
            let mut blocks = BTreeSet::new();
            let mut bricks = BTreeSet::new();
            for time in 0..times {
                for channel in 0..channels {
                    for z in 0..gz { for y in 0..gy { for x in 0..gx {
                        let key = BrickKey { time, channel, level: 2, coord: [x, y, z] };
                        blocks.insert(shape.block_of(key));
                        bricks.insert(key);
                    }}}
                }
            }
            let mut listed = BTreeSet::new();
            for block in blocks {
                for key in shape.bricks_of(block, grid, channels, times) {
                    prop_assert_eq!(shape.block_of(key), block);
                    prop_assert!(listed.insert(key), "a brick is listed twice");
                }
            }
            prop_assert_eq!(listed, bricks);
        }
    }
}
