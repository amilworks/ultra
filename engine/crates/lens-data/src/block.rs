//! Gathers the samples of a block from the chunks that hold them.

use lens_core::{BlockRequest, BrickKey, BrickStats, SourceInfo, VoxelType, cells};

use crate::{
    chunk::Samples,
    grid::{Grid, Region},
    samples::{self, Converter, Place},
    zarr::DataType,
};

/// The bricks of one block.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    /// What was asked for.
    pub request: BlockRequest,
    /// All bricks of the block, in the order of [`lens_core::BlockShape::bricks_of`].
    pub bricks: Vec<(BrickKey, BrickStats)>,
    /// Every brick that needs memory ([`BrickStats::is_stored`]), one after the other. First
    /// its samples, little-endian, in the brick's order of memory
    /// ([`lens_core::BrickShape::order`]). A brick at the edge of the data has its full
    /// size; what lies outside the data is not defined. Then the ranges of its
    /// [cells](lens_core::cells), if it has any.
    pub data: Vec<u8>,
}

/// A brick that is being put together.
#[derive(Debug)]
struct Part {
    key: BrickKey,
    /// Its samples that lie inside the data.
    region: Region,
    /// Whether some samples come from a chunk that was never stored.
    is_absent: bool,
}

#[derive(Debug)]
pub(crate) struct Builder {
    request: BlockRequest,
    /// The samples of the whole block.
    region: Region,
    converter: Converter,
    parts: Vec<Part>,
    /// Bytes of one brick, and how many of them are samples.
    brick_bytes: usize,
    sample_bytes: usize,
    data: Vec<u8>,
}

impl Builder {
    /// `None` if there is no such block.
    pub(crate) fn new(
        info: &SourceInfo,
        grid: &Grid,
        data_type: DataType,
        request: BlockRequest,
    ) -> Option<Self> {
        let level = info.levels.get(request.key.level as usize)?;
        let channels = u32::try_from(info.channels.len()).ok()?;
        let parts: Vec<_> = request
            .shape
            .bricks_of(request.key, request.brick.grid(level.geometry.size), channels, info.times)
            .map(|key| Part { key, region: grid.brick(&request, key), is_absent: false })
            .collect();
        if parts.is_empty() {
            return None;
        }
        let sample_bytes = usize::try_from(request.brick.sample_bytes(info.voxel)).ok()?;
        let brick_bytes = usize::try_from(request.brick.bytes(info.voxel)).ok()?;
        let data = vec![0; brick_bytes.checked_mul(parts.len())?];
        let region = grid.region(&request);
        let converter = Converter { from: data_type, to: info.voxel, no_data: info.no_data };
        Some(Self { request, region, converter, parts, brick_bytes, sample_bytes, data })
    }

    pub(crate) fn region(&self) -> &Region {
        &self.region
    }

    /// Copies what the block needs from a chunk. Returns `false` when the chunk is too
    /// short.
    #[must_use]
    pub(crate) fn add(&mut self, chunk: &Samples<'_>) -> bool {
        let extent = chunk.grid.extent(chunk.chunk);
        let order = self.request.brick.order();
        let steps = steps(&self.request);
        let buffers = self.data.chunks_exact_mut(self.brick_bytes.max(1));
        for (part, buffer) in self.parts.iter_mut().zip(buffers) {
            let shared = part.region.intersect(&extent);
            if shared.is_empty() {
                continue;
            }
            part.is_absent |= chunk.is_fill;
            let first = order
                .map(|axis| (shared.along(axis).start - part.region.along(axis).start) as usize)
                .into_iter()
                .zip(steps)
                .map(|(index, step)| index * step)
                .sum();
            let size = order.map(|axis| shared.along(axis).len());
            let from = (chunk.bytes, chunk.place(&shared, order));
            if !self.converter.copy(size, from, (buffer, Place { first, steps })) {
                return false;
            }
        }
        true
    }

    /// Looks at what has come together, and leaves out bricks that need no samples.
    pub(crate) fn finish(self) -> Block {
        let Self { request, converter, parts, brick_bytes, sample_bytes, mut data, .. } = self;
        let voxel = converter.to;
        // Float samples without a value are marked as missing by now.
        let no_data = converter.no_data.filter(|_| voxel != VoxelType::F32);
        let no_data = no_data.map(|code| voxel.no_data(code));
        let place = Place { first: 0, steps: steps(&request) };
        let mut bricks = Vec::with_capacity(parts.len());
        let mut end = 0;
        for (i, part) in parts.into_iter().enumerate() {
            let start = i * brick_bytes;
            let samples = data.get(start..start + sample_bytes).unwrap_or_default();
            let inside = request.brick.order().map(|axis| part.region.along(axis).clone());
            let size = inside.clone().map(|range| range.len());
            let stats = if request.brick.is_planar() {
                samples::measure(voxel, no_data, size, (samples, place))
            } else {
                let half = request.brick.stored_size().to_array().map(|n| n as usize / 2);
                samples::measure_eighths(voxel, no_data, (size, half), (samples, place))
            };
            if stats.is_stored() {
                if start != end {
                    // Bricks that need no memory have left a gap.
                    data.copy_within(start..start + sample_bytes, end);
                }
                let brick = data.get_mut(end..end + brick_bytes).unwrap_or_default();
                if let Some((samples, ranges)) = brick.split_at_mut_checked(sample_bytes) {
                    let inside = inside.map(|range| range.end - range.start).into();
                    let fits =
                        cells::measure(request.brick, voxel, inside, no_data, samples, ranges);
                    debug_assert!(fits, "both buffers have the size of the brick");
                }
                end += brick_bytes;
            }
            bricks.push((part.key, BrickStats { absent: part.is_absent, ..stats }));
        }
        data.truncate(end);
        Block { request, bricks, data }
    }
}

/// From one sample of a brick to the next along each axis of memory.
fn steps(request: &BlockRequest) -> [usize; 3] {
    let [x, y, _] = request.brick.stored_size().to_array().map(|n| n as usize);
    [1, x, x * y]
}
