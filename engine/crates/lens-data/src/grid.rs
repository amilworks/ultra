//! How the samples of one level are spread over chunks and stored objects.
//!
//! Everything here is in the fixed order time, channel, z, y, x, whatever the order of
//! the array's own dimensions is.

use std::ops::Range;

use lens_core::{Axis, BlockRequest, BrickKey, LevelGeometry, glam::UVec3, num};

use crate::{
    dataset::{LevelArray, Role},
    zarr::Shard,
};

/// The five axes in the order of the arrays below.
const AXES: [Role; 5] = [Role::T, Role::C, Role::Z, Role::Y, Role::X];

/// The golden ratio as a fraction of a full turn.
const GOLDEN: u128 = 0x9e37_79b9_7f4a_7c15;
const TURN: u128 = 1 << 64;

/// Picks the entry of a spatial axis.
const fn pick<T>([_, _, z, y, x]: &[T; 5], axis: Axis) -> &T {
    match axis {
        Axis::X => x,
        Axis::Y => y,
        Axis::Z => z,
    }
}

/// The most stored bytes that so many plain ones can have. Compressed data may be a little
/// larger than the plain data, not much larger.
pub(crate) const fn most_stored(plain: u64) -> u64 {
    plain.saturating_mul(2).saturating_add(64 << 10)
}

/// Names one chunk of a data set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ChunkId {
    /// The number of its array.
    pub(crate) array: u32,
    /// Position in the grid of chunks.
    pub(crate) index: [u32; 5],
}

/// Names one stored object of a data set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ObjectId {
    pub(crate) array: u32,
    pub(crate) index: [u32; 5],
}

/// A box of samples.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Region(pub(crate) [Range<u32>; 5]);

/// The grid of one array.
#[derive(Clone, Debug)]
pub(crate) struct Grid {
    array: u32,
    /// The level whose samples it has.
    pub(crate) level: u32,
    /// Samples along each axis.
    pub(crate) size: [u32; 5],
    /// Samples in a chunk.
    pub(crate) chunk: [u32; 5],
    /// Distance between neighbouring samples in a decoded chunk, in samples.
    strides: [usize; 5],
    /// Size of a decoded chunk.
    pub(crate) chunk_bytes: u64,
    /// For each dimension of the array the axis it stands for, if it does, and the
    /// number of chunks that a stored object holds along it.
    dimensions: Vec<(Option<usize>, u32)>,
}

impl Grid {
    /// The grid of an array with this number, and the samples of this level.
    pub(crate) fn new(number: u32, level: u32, array: &LevelArray) -> Self {
        let meta = &array.meta;
        let along = |sizes: &[u64], role: Role| -> u32 {
            let size = array.dimension(role).and_then(|d| sizes.get(d)).copied().unwrap_or(1);
            u32::try_from(size).unwrap_or(u32::MAX)
        };
        // Walk from the fastest dimension of the stored chunk to the slowest.
        let mut strides = [0; 5];
        let mut step = 1_usize;
        for &dimension in meta.order.iter().rev() {
            let role = array.roles.get(dimension).copied().unwrap_or(Role::Fixed);
            if let Some(slot) =
                AXES.iter().position(|&axis| axis == role).and_then(|i| strides.get_mut(i))
            {
                *slot = step;
            }
            let count = meta.chunk().get(dimension).copied().unwrap_or(1);
            step = step.saturating_mul(usize::try_from(count).unwrap_or(usize::MAX));
        }
        let per_object = |(&object, &chunk): (&u64, &u64)| {
            u32::try_from(object.div_ceil(chunk.max(1))).unwrap_or(u32::MAX).max(1)
        };
        Self {
            array: number,
            level,
            size: AXES.map(|role| along(&meta.shape, role)),
            chunk: AXES.map(|role| along(meta.chunk(), role)),
            strides,
            chunk_bytes: meta.chunk_bytes(),
            dimensions: array
                .roles
                .iter()
                .map(|role| AXES.iter().position(|axis| axis == role))
                .zip(meta.object.iter().zip(meta.chunk()).map(per_object))
                .collect(),
        }
    }

    /// The most bytes that a chunk may have as it is stored.
    pub(crate) const fn most_stored(&self) -> u64 {
        most_stored(self.chunk_bytes)
    }

    /// Distance between neighbouring samples along a spatial axis in a decoded chunk.
    pub(crate) const fn stride(&self, axis: Axis) -> usize {
        *pick(&self.strides, axis)
    }

    /// The samples that a block asks for, without what lies outside the level.
    pub(crate) fn region(&self, request: &BlockRequest) -> Region {
        let BlockRequest { brick, shape, key } = request;
        let bricks = shape.bricks * brick.size();
        let [x, y, z] = key.coord;
        let first = [key.time, key.channel, z, y, x];
        let count = [shape.times, shape.channels, bricks.z, bricks.y, bricks.x];
        self.limit(first, count)
    }

    /// The samples of one brick, without what lies outside the level.
    pub(crate) fn brick(&self, request: &BlockRequest, key: BrickKey) -> Region {
        let size = request.brick.size();
        let [x, y, z] = key.coord;
        self.limit([key.time, key.channel, z, y, x], [1, 1, size.z, size.y, size.x])
    }

    /// The box number `index` of boxes with `count` samples.
    fn limit(&self, index: [u32; 5], count: [u32; 5]) -> Region {
        let mut ranges = [0..0, 0..0, 0..0, 0..0, 0..0];
        let parts = ranges.iter_mut().zip(index).zip(count).zip(self.size);
        for (((range, index), count), size) in parts {
            let start = index.saturating_mul(count).min(size);
            *range = start..start.saturating_add(count).min(size);
        }
        Region(ranges)
    }

    /// The chunks that hold a region, in the order they are stored.
    pub(crate) fn chunks(&self, region: &Region) -> Vec<ChunkId> {
        let mut ranges = [0..0, 0..0, 0..0, 0..0, 0..0];
        for ((out, range), chunk) in ranges.iter_mut().zip(&region.0).zip(self.chunk) {
            if range.is_empty() {
                return Vec::new();
            }
            *out = range.start / chunk..(range.end - 1) / chunk + 1;
        }
        let [ts, cs, zs, ys, xs] = ranges;
        let mut out = Vec::new();
        for t in ts {
            for c in cs.clone() {
                for z in zs.clone() {
                    for y in ys.clone() {
                        for x in xs.clone() {
                            out.push(ChunkId { array: self.array, index: [t, c, z, y, x] });
                        }
                    }
                }
            }
        }
        out
    }

    /// The samples of a chunk that lie inside the level.
    pub(crate) fn extent(&self, chunk: ChunkId) -> Region {
        self.limit(chunk.index, self.chunk)
    }

    /// Where the first sample of `part` is in a decoded chunk that holds it.
    pub(crate) fn offset(&self, chunk: ChunkId, part: &Region) -> usize {
        let axes = part.0.iter().zip(chunk.index).zip(self.chunk).zip(self.strides);
        axes.map(|(((range, index), chunk), stride)| {
            range.start.saturating_sub(index.saturating_mul(chunk)) as usize * stride
        })
        .sum()
    }

    /// All samples of a channel at one time point.
    pub(crate) const fn all(&self, time: u32, channel: u32) -> Region {
        let [_, _, z, y, x] = self.size;
        Region([time..time + 1, channel..channel + 1, 0..z, 0..y, 0..x])
    }

    /// The samples of a channel at one time point that are in a box of level 0: from the first sample
    /// along x, y and z to before the last. `geometry` is that of this level.
    pub(crate) fn within(
        &self,
        time: u32,
        channel: u32,
        geometry: &LevelGeometry,
        [from, to]: [UVec3; 2],
    ) -> Region {
        // A sample reaches half of the way to its neighbours. Without the edge, rounding would
        // decide whether one that only touches the box is in it.
        let edge = |at: UVec3| geometry.from_base(at.as_dvec3() - 0.5) + 0.5;
        let first = (edge(from) + num::EDGE).floor();
        // The ends of an empty box can lie within one sample, which is not in it either.
        let last = if from.cmplt(to).all() { (edge(to) - num::EDGE).ceil() } else { first };
        let [x, y, z] = [0, 1, 2].map(|i| num::ceil_u32(first[i])..num::ceil_u32(last[i]));
        Region([time..time + 1, channel..channel + 1, z, y, x]).intersect(&self.all(time, channel))
    }

    /// The first chunk along each axis that holds a part of a region at one time point, and their
    /// number.
    fn chunks_along(&self, region: &Region) -> [(u32, u128); 5] {
        let mut along = [(0, 1); 5];
        for ((along, range), chunk) in along.iter_mut().zip(&region.0).zip(self.chunk).skip(2) {
            let first = range.start / chunk;
            *along = (first, (range.end.div_ceil(chunk) - first).into());
        }
        along
    }

    /// How many chunks hold a part of a region at one time point.
    pub(crate) fn chunks_at_once(&self, region: &Region) -> u128 {
        self.chunks_along(region).iter().map(|(_, chunks)| chunks).product()
    }

    /// Up to `count` places to look at a region: chunks, and for each of them one of the
    /// `times`. They are spread evenly, and every time point shows other ones, as long as
    /// there are any. The chunk in the middle is always among them, because what somebody
    /// wants to show is often there and nowhere else.
    pub(crate) fn spread(&self, region: &Region, times: &[u32], count: u64) -> Vec<(ChunkId, u32)> {
        let along = self.chunks_along(region);
        let size = along.map(|(_, chunks)| chunks);
        if size.contains(&0) {
            return Vec::new();
        }
        let total: u128 = size.iter().product();
        let looks = times.len().max(1) as u128;
        let each = (u128::from(count) / looks).max(1).min(total);
        let place = |i: u128| {
            // One behind the other, in the middle of each of so many equal parts.
            let mut rest = (2 * i + 1) * total / (2 * each * looks);
            let mut index = [0_u128; 5];
            for (index, size) in index.iter_mut().zip(size).rev() {
                let step = rest % size;
                rest /= size;
                // Every row begins somewhere else, or all chunks might lie in the same
                // column. Steps of the golden ratio do not come by the same place again.
                let turn = rest % TURN * GOLDEN % TURN * size / TURN;
                *index = (step + turn) % size;
            }
            index
        };
        // All of them are moved together until one is in the middle. What goes out on one side
        // comes in on the other, so they stay different.
        let center = place(each * looks / 2);
        let [t, c, ..] = self.chunk;
        let places = (0..each * looks).zip(times.iter().cycle()).map(|(i, &time)| {
            let mut index = [time / t, region.0[1].start / c, 0, 0, 0];
            let moved = index.iter_mut().zip(place(i)).zip(center).zip(along).skip(2);
            for (((index, place), center), (first, size)) in moved {
                let moved = (place + size / 2 + size - center) % size;
                *index = first + u32::try_from(moved).unwrap_or(0);
            }
            (ChunkId { array: self.array, index }, time)
        });
        places.collect()
    }

    /// The object that holds a chunk, and the chunk's place in the object's index.
    pub(crate) fn object(&self, chunk: ChunkId) -> (ObjectId, usize) {
        let mut object = chunk.index;
        let mut place = 0_usize;
        for &(axis, count) in &self.dimensions {
            // A dimension without a meaning has one sample, so it is the first chunk.
            let index = axis.and_then(|axis| object.get_mut(axis));
            let inside = index.map_or(0, |index| {
                let inside = *index % count;
                *index /= count;
                inside
            });
            place = place * count as usize + inside as usize;
        }
        (ObjectId { array: self.array, index: object }, place)
    }

    /// The chunk at a place in an object. `None` if it lies outside the picture.
    pub(crate) fn chunk_at(&self, object: ObjectId, mut place: usize) -> Option<ChunkId> {
        let mut index = object.index;
        for &(axis, count) in self.dimensions.iter().rev() {
            let inside = u32::try_from(place % count as usize).ok()?;
            place /= count as usize;
            match axis.and_then(|axis| index.get_mut(axis)) {
                Some(index) => *index = index.checked_mul(count)?.checked_add(inside)?,
                // The picture has one sample along this dimension.
                None if inside > 0 => return None,
                None => {}
            }
        }
        let mut axes = index.iter().zip(self.chunk).zip(self.size);
        let is_inside = axes.all(|((&index, chunk), size)| index < size.div_ceil(chunk));
        is_inside.then_some(ChunkId { array: self.array, index })
    }

    /// The chunks of an object that lie inside the picture.
    pub(crate) fn chunks_in(&self, object: ObjectId) -> impl Iterator<Item = (ChunkId, usize)> {
        let places = 0..self.chunks_per_object();
        places.filter_map(move |place| Some((self.chunk_at(object, place)?, place)))
    }

    /// Chunks in one stored object.
    pub(crate) fn chunks_per_object(&self) -> usize {
        self.dimensions.iter().map(|&(_, count)| count as usize).product()
    }

    /// The path of an object in the store.
    pub(crate) fn path(&self, array: &LevelArray, object: ObjectId) -> String {
        let index: Vec<u64> = self
            .dimensions
            .iter()
            .map(|(axis, _)| axis.and_then(|a| object.index.get(a)).copied().unwrap_or(0).into())
            .collect();
        let key = array.meta.key(&index);
        if array.path.is_empty() { key } else { format!("{}/{key}", array.path) }
    }
}

impl Region {
    /// Its extent along a spatial axis.
    pub(crate) const fn along(&self, axis: Axis) -> &Range<u32> {
        pick(&self.0, axis)
    }

    /// The same at another time point.
    pub(crate) fn at(&self, time: u32) -> Self {
        let [_, channel, z, y, x] = self.0.clone();
        Self([time..time + 1, channel, z, y, x])
    }

    /// The part that two regions share.
    pub(crate) fn intersect(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for (a, b) in out.0.iter_mut().zip(&other.0) {
            *a = a.start.max(b.start)..a.end.min(b.end).max(a.start.max(b.start));
        }
        out
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.iter().any(Range::is_empty)
    }

    /// How many samples it has.
    pub(crate) fn samples(&self) -> u64 {
        self.0.iter().map(|range| range.len() as u64).product()
    }
}

/// Where the chunks of an object are: for each the first byte and the number of bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ShardIndex(Vec<[u64; 2]>);

impl ShardIndex {
    /// Stands for a chunk that was not stored.
    const ABSENT: [u64; 2] = [u64::MAX; 2];

    /// Size of the encoded index of `chunks` chunks.
    pub(crate) const fn bytes(shard: &Shard, chunks: usize) -> usize {
        chunks * 16 + if shard.index_checksum { 4 } else { 0 }
    }

    /// Reads an index. `None` when it is damaged.
    pub(crate) fn parse(shard: &Shard, chunks: usize, bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::bytes(shard, chunks) {
            return None;
        }
        let entries = bytes.get(..chunks * 16)?;
        if shard.index_checksum {
            let stored = u32::from_le_bytes(bytes.get(chunks * 16..)?.try_into().ok()?);
            if stored != crate::codec::crc32c(entries) {
                return None;
            }
        }
        let (words, _) = entries.as_chunks::<8>();
        let read = |word: [u8; 8]| match shard.index_big_endian {
            true => u64::from_be_bytes(word),
            false => u64::from_le_bytes(word),
        };
        let (pairs, _) = words.as_chunks::<2>();
        let places: Vec<[u64; 2]> = pairs.iter().map(|pair| pair.map(read)).collect();
        let is_sound = |&place: &[u64; 2]| {
            let [first, count] = place;
            place == Self::ABSENT || first.checked_add(count).is_some()
        };
        places.iter().all(is_sound).then_some(Self(places))
    }

    /// Where a chunk is. `None` if it was not stored, so it consists of the fill value.
    pub(crate) fn chunk(&self, place: usize) -> Option<Range<u64>> {
        let &[first, count] = self.0.get(place).filter(|place| **place != Self::ABSENT)?;
        Some(first..first.saturating_add(count))
    }

    /// The memory it takes.
    pub(crate) const fn size(&self) -> usize {
        size_of::<[u64; 2]>() * self.0.capacity()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use super::*;

    /// A grid of single samples: every chunk is one.
    fn grid(size: [u32; 5]) -> Grid {
        let dimensions = (0..5).map(|axis| (Some(axis), 1)).collect();
        let (array, level, chunk, strides) = (0, 0, [1; 5], [1; 5]);
        Grid { array, level, size, chunk, strides, chunk_bytes: 1, dimensions }
    }

    proptest! {
        #[test]
        fn every_time_point_shows_other_chunks(
            size in (1_u32..5, 1_u32..5, 1_u32..40, 1_u32..40, 1_u32..40),
            looks in 1_u32..4,
            count in 0_u64..200,
        ) {
            let grid = grid(size.into());
            let times: Vec<u32> = (0..size.0.min(looks)).collect();
            let channel = size.1 - 1;
            let places = grid.spread(&grid.all(0, channel), &times, count);
            let all = u64::from(size.2 * size.3 * size.4);
            let each = (count / times.len() as u64).clamp(1, all);
            prop_assert_eq!(places.len() as u64, each * times.len() as u64);
            let mut seen = BTreeSet::new();
            for &time in &times {
                let there: BTreeSet<ChunkId> =
                    grid.chunks(&grid.all(time, channel)).into_iter().collect();
                let chunks = places.iter().filter(|place| place.1 == time).map(|place| place.0);
                let chunks: BTreeSet<ChunkId> = chunks.collect();
                prop_assert_eq!(chunks.len() as u64, each);
                prop_assert!(chunks.is_subset(&there));
                seen.extend(chunks.iter().map(|chunk| [2, 3, 4].map(|axis| chunk.index[axis])));
            }
            prop_assert_eq!(seen.len() as u64, (each * times.len() as u64).min(all));
            let middle = [size.2 / 2, size.3 / 2, size.4 / 2];
            prop_assert!(seen.contains(&middle), "the middle is not among {:?}", seen);
        }
    }

    proptest! {
        /// Each covers `factor` samples of level 0. One that only touches the box is outside.
        #[test]
        fn a_box_holds_the_samples_that_reach_into_it(
            (count, factor) in (1_u32..60, 1_u32..5),
            [from, to] in [0_u32..260, 0_u32..260],
        ) {
            let size = UVec3::new(count * factor, 1, 1);
            let geometry = LevelGeometry::averaged(size, UVec3::new(factor, 1, 1));
            let ends = [UVec3::new(from, 0, 0), UVec3::new(to, 1, 1)];
            let region = grid([1, 1, 1, 1, count]).within(0, 0, &geometry, ends);
            for i in 0..count {
                let reaches = from < to && i * factor < to && from < (i + 1) * factor;
                prop_assert_eq!(region.0[4].contains(&i), reaches, "{} in {:?}", i, region);
            }
        }
    }

    #[test]
    fn a_box_without_a_size_holds_nothing() {
        let geometry = LevelGeometry::averaged(UVec3::new(54, 1, 1), UVec3::new(3, 1, 1));
        for (from, to) in [(52, 52), (53, 52), (60, 70)] {
            let ends = [UVec3::new(from, 0, 0), UVec3::new(to, 1, 1)];
            let region = grid([1, 1, 1, 1, 18]).within(0, 0, &geometry, ends);
            assert!(region.0[4].is_empty(), "{from} to {to}: {region:?}");
        }
    }

    /// Objects of 2 × 3 × 2 × 2 chunks, one of them along a dimension that means nothing to us.
    #[test]
    fn every_place_in_an_object_has_its_own_chunk() {
        let dimensions = vec![(Some(0), 2), (None, 3), (Some(4), 2), (Some(2), 2)];
        let grid = Grid { dimensions, chunk: [1, 1, 2, 1, 1], ..grid([3, 1, 7, 1, 5]) };
        let mut chunks = 0;
        for index in
            [0, 1].map(|t| [0, 1].map(|z| [0, 1, 2].map(|x| [t, 0, z, 0, x]))).concat().concat()
        {
            let object = ObjectId { array: 0, index };
            for (chunk, place) in grid.chunks_in(object) {
                assert_eq!(grid.object(chunk), (object, place));
                chunks += 1;
            }
        }
        assert_eq!(chunks, 3 * 4 * 5, "three time points, four chunks along z and five along x");
    }

    #[test]
    fn spread_chunks_do_not_all_lie_in_one_column() {
        for (size, count) in [([1, 1, 1, 16, 16], 8), ([1, 1, 30, 16, 16], 24)] {
            let grid = grid(size);
            let places = grid.spread(&grid.all(0, 0), &[0], count);
            for axis in [3, 4] {
                let quarters = places.iter().map(|(chunk, _)| chunk.index[axis] / 4);
                assert_eq!(quarters.collect::<BTreeSet<u32>>().len(), 4, "{places:?}");
            }
        }
        // The longest axes there are.
        let grid = grid([1, 1, u32::MAX, u32::MAX, u32::MAX]);
        assert_eq!(grid.spread(&grid.all(0, 0), &[0], 64).len(), 64);
    }
}
