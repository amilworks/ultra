//! How a source is cut into bricks and blocks, and how much memory it gets.

use lens_core::{
    Axis, BlockKey, BlockRequest, BlockShape, BrickShape, Level, Semantics, SourceInfo, cells,
    glam::UVec3,
    num,
    source::ChunkShape,
    view::{Look, View},
};

use crate::{
    atlas::BrickId,
    frame::AtlasSpec,
    loading::{Loader, Urgency, Wish},
    planner::Limits,
    quick::QuickMap,
    sight::stages,
};

/// A slice is read from cubes only if the chunks of the file are at least this deep.
const DEEP: u32 = 48;
/// The channels of a colour picture. A fourth one is ignored.
const COLORS: u32 = 3;

/// The brick shape for everything that a viewport can look at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cuts {
    /// For slices across each axis: as they are loaded, and as they can be cut from what the volume
    /// has brought.
    slices: [[BrickShape; 2]; 3],
    volume: BrickShape,
}

impl Cuts {
    /// Slices are cut into flat bricks: a new slice then costs one slice of memory. When
    /// chunks are deep, though, cubes load less often, and share memory with the volume.
    /// They are used across x and y while three slices beside a volume have room for them.
    pub(crate) fn new(info: &SourceInfo, limits: &Limits) -> Self {
        let size = info.size();
        let edge = |samples: u32| {
            let edge = samples.min(limits.cube_edge).max(1).next_power_of_two();
            u8::try_from(edge.ilog2()).unwrap_or(0).min(6)
        };
        // A stack of 20 slices does not need bricks 64 slices deep, but no brick is thinner
        // than the cells whose ranges a volume reads.
        let full = edge(u32::MAX);
        let depth = edge(size.z.max(cells::EDGE));
        let volume = BrickShape::from_log2(full, full, depth).unwrap_or(BrickShape::CUBE);
        let channels = info.channels.len().min(View::MAX_CHANNELS) as u64;
        let room = room(for_slices(affordable(info, limits)), 3, volume);
        let slices = Axis::ALL.map(|normal| {
            let planar = BrickShape::planar(normal);
            let Some(level) = info.levels.first() else { return [planar; 2] };
            let layer = |level: &Level| {
                let mut grid = volume.grid(level.geometry.size);
                grid[normal.index()] = 1;
                num::volume(grid) * channels
            };
            let loaded = stages(info.levels.len()).filter_map(|(_, at)| info.levels.get(at));
            let has_room = normal != Axis::Z && loaded.map(layer).sum::<u64>() <= room;
            let depth = [level.chunk.x, level.chunk.y, level.chunk.z][normal.index()];
            let cut = if has_room && depth >= DEEP { volume } else { planar };
            // Cubes are never cut from chunks that are there for slices, however deep those are.
            [if level.across[normal.index()].is_some() { planar } else { cut }, cut]
        });
        Self { slices, volume }
    }

    /// The brick shape for a viewport.
    pub(crate) fn brick(&self, look: Look) -> BrickShape {
        look.normal().map_or(self.volume, |normal| self.slices[normal.index()][0])
    }

    /// The shape in which the volume may have brought what a slice needs, if that is another one.
    pub(crate) fn of_volume(&self, look: Look) -> Option<BrickShape> {
        let [loaded, brought] = self.slices[look.normal()?.index()];
        (brought != loaded).then_some(brought)
    }

    /// The memory for a source: enough for all of it, up to the budget. Data one sample thick
    /// gets it for slices across z only: nobody looks at it as a volume. Slices that can be cut
    /// from what the volume has brought share the memory with it.
    pub(crate) fn atlas(&self, info: &SourceInfo, limits: &Limits) -> AtlasSpec {
        let looks: &[Look] =
            if info.is_volume() { &[Look::Z, Look::Y, Look::X, Look::Volume] } else { &[Look::Z] };
        let mut shapes: Vec<BrickShape> = Vec::new();
        for &look in looks {
            let shape = self.of_volume(look).unwrap_or(self.brick(look));
            if !shapes.contains(&shape) {
                shapes.push(shape);
            }
        }
        let pages = |shape: &BrickShape| {
            let bricks: u64 = info
                .levels
                .iter()
                .map(|level| num::volume(shape.grid(level.geometry.size)))
                .fold(0, u64::saturating_add)
                .saturating_mul(info.channels.len() as u64)
                .saturating_mul(u64::from(info.times));
            bricks.div_ceil(num::volume(AtlasSpec::slots(*shape)))
        };
        let needed = shapes.iter().map(pages).fold(0, u64::saturating_add);
        let affordable = affordable(info, limits);
        let count = |pages: u64| u32::try_from(pages).unwrap_or(u32::MAX).max(1);
        let (wanted, most) = (count(needed.min(affordable)), count(affordable));
        AtlasSpec { pages: arrange(wanted, most, limits.texture_edge), voxel: info.voxel }
    }
}

/// The pages that the budget allows.
fn affordable(info: &SourceInfo, limits: &Limits) -> u64 {
    limits.gpu_bytes / AtlasSpec::page_bytes(info.voxel)
}

/// How many of the pages slices beside a volume get, at most.
pub(crate) fn for_slices(pages: u64) -> u64 {
    pages.div_ceil(2)
}

/// How many bricks each of some viewports may use that share these pages.
pub(crate) fn room(pages: u64, viewports: u64, brick: BrickShape) -> u64 {
    let slots = num::volume(AtlasSpec::slots(brick));
    if pages >= viewports {
        // Whole pages, so that nobody needs a part of one more.
        pages / viewports * slots
    } else {
        pages * slots / viewports
    }
}

/// Arranges pages in a texture with edges up to `edge` samples: `wanted` ones, or as many as
/// possible. Not every number is a box, so there may be a few more, but never more than
/// `most`. Among equals the one closest to a cube is best.
fn arrange(wanted: u32, most: u32, edge: u32) -> UVec3 {
    let limit = (UVec3::splat(edge.min(AtlasSpec::MAX_EDGE)) / AtlasSpec::PAGE).max(UVec3::ONE);
    let mut best = UVec3::ONE;
    let rank = |pages: UVec3| {
        let count = pages.element_product();
        let longest = (pages * AtlasSpec::PAGE).max_element();
        (count.min(wanted), std::cmp::Reverse((count, longest)))
    };
    for y in 1..=limit.y {
        for x in 1..=limit.x.min(most / y) {
            let layer = x * y;
            let pages = UVec3::new(x, y, wanted.div_ceil(layer).min(most / layer).min(limit.z));
            if rank(pages) > rank(best) {
                best = pages;
            }
        }
    }
    best
}

/// How the levels of a source are cut into blocks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Blocks<'a> {
    pub(crate) info: &'a SourceInfo,
    pub(crate) limits: &'a Limits,
}

/// What has to be fetched for a block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Fetch {
    /// The decoded size of what the file has of the block. Bricks at its edges are not full, and
    /// counting them as such would make the line look faster than it is.
    block_bytes: u64,
    /// In how many answers the chunks of the block arrive, at most.
    answers: u64,
    /// The decoded size of these chunks,
    bytes: u64,
    /// and of what they have inside the picture. The rest is padding, which hardly takes any room
    /// on the line.
    line_bytes: u64,
    /// The name of the first chunk. Blocks that touch the same chunks have the same one.
    chunk: u64,
    /// The name of what holds this chunk. Blocks with the same one go to the same worker.
    affinity: u64,
    /// Whether the server has to compute it.
    is_computed: bool,
}

impl Blocks<'_> {
    /// A level in the chunks that such bricks are cut from.
    fn level(self, brick: BrickShape, level: u32) -> Option<Level> {
        Some(self.info.levels.get(level as usize)?.cut_across(brick.normal()))
    }

    pub(crate) fn shape(self, brick: BrickShape, level: u32) -> BlockShape {
        let whole = ChunkShape { x: 1, y: 1, z: 1, c: 1, t: 1 };
        let chunk = self.level(brick, level).map_or(whole, |level| level.chunk);
        if self.info.semantics == Semantics::Rgb {
            // They arrive together, wherever they are. Sharp red over coarse green and blue would
            // have colours that the file does not have.
            let pixel_bytes = u64::from(COLORS) * self.voxel_bytes();
            let one = BlockShape::choose(brick, chunk, pixel_bytes, self.limits.block_bytes);
            return BlockShape { channels: COLORS, ..one };
        }
        BlockShape::choose(brick, chunk, self.voxel_bytes(), self.limits.block_bytes)
    }

    fn voxel_bytes(self) -> u64 {
        self.info.voxel.size() as u64
    }

    /// The block that brings a brick.
    pub(crate) fn block_of(self, (brick, key): BrickId) -> (BrickShape, BlockKey) {
        (brick, self.shape(brick, key.level).block_of(key))
    }

    /// Whether a brick will not arrive unless somebody does something about it. Nearly always all
    /// of them do, and nobody has to look for blocks.
    pub(crate) fn is_lost(self, loader: &Loader, brick: BrickId) -> bool {
        !loader.is_well() && loader.has_given_up(&self.block_of(brick))
    }

    fn fetch(self, brick: BrickShape, shape: BlockShape, block: BlockKey) -> Fetch {
        let Some(level) = &self.level(brick, block.level) else { return Fetch::default() };
        let span = shape.bricks * brick.size();
        let first = UVec3::from(block.coord).saturating_mul(span);
        let inside = level.geometry.size.saturating_sub(first).min(span);
        let planes = u64::from(shape.channels) * u64::from(shape.times);
        // Along the channels and in time, nearly every block lies in one chunk. Only the colours
        // of a picture may be in chunks of their own.
        let colors = shape.channels.div_ceil(level.chunk.c.max(1));
        let (channels, times) = (level.chunk.c.max(1) * colors, level.chunk.t.max(1));
        let channel = block.channel.saturating_mul(shape.channels) / channels;
        let time = block.time.saturating_mul(shape.times) / times;
        let end = first.saturating_add(span);
        let ChunkShape { x: width, y: height, z: depth, .. } = level.chunk;
        let chunks = num::volume(level.chunks_touched(first, end));
        let whole = [
            chunks,
            num::volume(UVec3::new(width, height, depth).max(UVec3::ONE)),
            u64::from(channels),
            u64::from(times),
        ];
        let filled = [
            num::volume(level.samples_touched(first, end)),
            part(channel, channels, self.info.channels.len()),
            part(time, times, self.info.times as usize),
        ];
        let bytes =
            |counts: &[u64]| counts.iter().copied().fold(self.voxel_bytes(), u64::saturating_mul);
        let place = |chunk: ChunkShape| {
            let time = block.time.saturating_mul(shape.times) / chunk.t.max(1);
            let channel = block.channel.saturating_mul(shape.channels) / chunk.c.max(1);
            let size = UVec3::new(chunk.x, chunk.y, chunk.z).max(UVec3::ONE);
            // A level may be there in several kinds of chunks, which differ in their size.
            let place = [size, first / size].map(|part| part.to_array());
            name([block.level, time, channel].into_iter().chain(place.into_iter().flatten()))
        };
        Fetch {
            block_bytes: bytes(&[num::volume(inside), planes]),
            answers: answers(level, first, end) * u64::from(colors),
            bytes: bytes(&whole),
            line_bytes: bytes(&filled),
            chunk: place(level.chunk),
            affinity: place(level.container.unwrap_or(level.chunk)),
            is_computed: level.computed,
        }
    }
}

/// FNV-1a.
fn name(parts: impl Iterator<Item = u32>) -> u64 {
    parts.fold(0xcbf2_9ce4_8422_2325, |hash, part| {
        (hash ^ u64::from(part)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// In how many answers the samples from `first` to before `end` arrive, at most. A container of
/// which at least half is needed arrives as a whole.
fn answers(level: &Level, first: UVec3, end: UVec3) -> u64 {
    let chunks = num::volume(level.chunks_touched(first, end));
    let Some(container) = level.container else { return chunks };
    let whole = Level { chunk: container, container: None, ..*level };
    let start = first / whole.chunk_size() * whole.chunk_size();
    let all = level.chunks_touched(start, start + whole.samples_touched(first, end));
    let ChunkShape { c, t, .. } = level.chunk;
    let planes = container.c.div_ceil(c.max(1)).saturating_mul(container.t.div_ceil(t.max(1)));
    if chunks.saturating_mul(2) >= num::volume(all).saturating_mul(planes.into()) {
        num::volume(whole.chunks_touched(first, end))
    } else {
        chunks
    }
}

/// How many of `count` things are in the box number `index`, of boxes for `length` of them.
fn part(index: u32, length: u32, count: usize) -> u64 {
    let before = u64::from(index) * u64::from(length);
    (count as u64).saturating_sub(before).min(length.into())
}

/// Collects the blocks of missing bricks, each block once.
#[derive(Debug)]
pub(crate) struct Wishes<'a> {
    blocks: Blocks<'a>,
    /// Where in the list each block is.
    known: QuickMap<(BrickShape, BlockKey), usize>,
    pub(crate) list: Vec<Wish>,
}

impl<'a> Wishes<'a> {
    pub(crate) fn new(blocks: Blocks<'a>) -> Self {
        Self { blocks, known: QuickMap::default(), list: Vec::new() }
    }

    /// Adds the block of a brick. Bricks come in the order in which they are loaded. A block is
    /// as urgent as its most urgent brick, which need not be the first.
    pub(crate) fn add(&mut self, (brick, key): BrickId, urgency: Urgency) {
        let shape = self.blocks.shape(brick, key.level);
        let block = shape.block_of(key);
        if let Some(wish) = self.known.get(&(brick, block)).and_then(|&at| self.list.get_mut(at)) {
            if urgency.rank() < wish.urgency.rank() {
                wish.urgency = urgency;
            }
            return;
        }
        self.known.insert((brick, block), self.list.len());
        let fetch = self.blocks.fetch(brick, shape, block);
        self.list.push(Wish {
            request: BlockRequest { brick, shape, key: block },
            bytes: fetch.block_bytes,
            answers: fetch.answers,
            chunk: fetch.chunk,
            chunk_bytes: fetch.bytes,
            line_bytes: fetch.line_bytes,
            affinity: fetch.affinity,
            is_computed: fetch.is_computed,
            urgency,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{ROUND, limits, source, with_flat_chunks};
    use lens_core::{BrickKey, VoxelType};

    #[test]
    fn small_files_get_little_memory() {
        let info = source(UVec3::new(200, 100, 1), &[UVec3::ONE]);
        let limits = limits(512);
        let atlas = Cuts::new(&info, &limits).atlas(&info, &limits);
        assert_eq!(atlas.page_count(), 1);
    }

    #[test]
    fn memory_stays_within_its_budget_and_the_texture_limit() {
        for (edge, mib) in [(256, 32), (512, 100), (2048, 300), (2048, 2000), (8192, 160)] {
            let limits = Limits { texture_edge: edge, ..limits(mib) };
            let info = source(UVec3::splat(4096), &[UVec3::ONE]);
            let atlas = Cuts::new(&info, &limits).atlas(&info, &limits);
            assert!(atlas.texture_size().max_element() <= edge, "{atlas:?}");
            let bytes = u64::from(atlas.page_count()) * AtlasSpec::page_bytes(atlas.voxel);
            assert!(bytes <= limits.gpu_bytes, "{atlas:?}");
            let possible = (edge / 256).pow(2) * (edge / 64);
            let affordable = u32::try_from(limits.gpu_bytes / AtlasSpec::page_bytes(info.voxel));
            let most = affordable.unwrap().min(possible);
            // Pages form a box, so that not every number is possible.
            assert!((most * 7 / 8..=most).contains(&atlas.page_count()), "{atlas:?} {most}");
        }
    }

    #[test]
    fn a_file_below_the_budget_gets_room_for_all_of_it() {
        for wanted in 1..=640 {
            let count = arrange(wanted, 640, 2048).element_product();
            assert!((wanted..=wanted + wanted / 16 + 1).contains(&count), "{wanted}: {count}");
            assert!(count <= 640);
        }
        assert_eq!(arrange(600, 640, 512), UVec3::new(2, 2, 8), "all that the texture holds");
    }

    #[test]
    fn slices_use_cubes_only_where_that_saves_loading() {
        let cut = |size, chunk_z, mib| {
            let mut info = source(size, &ROUND);
            info.levels[0].chunk.z = chunk_z;
            if chunk_z == 1 {
                info.levels[0].chunk = ChunkShape { x: 512, y: 512, z: 1, c: 1, t: 1 };
            }
            let cuts = Cuts::new(&info, &limits(mib));
            [Look::X, Look::Y, Look::Z].map(|look| cuts.brick(look).is_planar())
        };
        assert_eq!(cut(UVec3::splat(512), 64, 512), [false, false, true]);
        assert_eq!(cut(UVec3::splat(2048), 64, 512), [true; 3], "a slice of cubes is too big");
    }

    #[test]
    fn slices_with_chunks_of_their_own_use_cubes_only_if_those_are_there_anyway() {
        let mut images = source(UVec3::new(512, 512, 100), &ROUND);
        images.levels[0].chunk = ChunkShape { x: 512, y: 512, z: 1, c: 1, t: 1 };
        let cuts = |info: &SourceInfo, look| {
            let cuts = Cuts::new(info, &limits(512));
            (cuts.brick(look), cuts.of_volume(look))
        };
        let flat = with_flat_chunks(images.clone());
        let planar = BrickShape::planar;
        for (look, axis) in [(Look::X, Axis::X), (Look::Y, Axis::Y)] {
            assert_eq!(cuts(&images, look), (BrickShape::CUBE, None));
            assert_eq!(cuts(&flat, look), (planar(axis), Some(BrickShape::CUBE)));
        }
        assert_eq!(cuts(&flat, Look::Z), (planar(Axis::Z), None));
        let mut deep = flat.clone();
        deep.levels[0].across[0] = Some(ChunkShape { x: 64, y: 256, z: 32, c: 1, t: 1 });
        assert_eq!(cuts(&deep, Look::X), cuts(&flat, Look::X), "however deep those are");
        let pages = [&images, &flat].map(|info| {
            let limits = limits(512);
            Cuts::new(info, &limits).atlas(info, &limits).page_count()
        });
        assert_eq!(pages[0], pages[1], "they take no more memory");
    }

    #[test]
    fn thin_stacks_get_thin_cubes() {
        let info = source(UVec3::new(512, 512, 20), &[UVec3::ONE]);
        let brick = Cuts::new(&info, &limits(512)).brick(Look::Volume);
        assert_eq!(brick.size(), UVec3::new(64, 64, 32));
    }

    #[test]
    fn a_brick_at_the_edge_counts_what_the_file_has_of_it() {
        let mut info = source(UVec3::new(91, 109, 91), &[UVec3::ONE]);
        info.levels[0].chunk = ChunkShape { x: 91, y: 109, z: 1, c: 1, t: 1 };
        let limits = limits(512);
        let mut wishes = Wishes::new(Blocks { info: &info, limits: &limits });
        let key = BrickKey { time: 0, channel: 0, level: 0, coord: [0, 0, 0] };
        for normal in Axis::ALL {
            wishes.add((BrickShape::planar(normal), key), Urgency::Wanted);
        }
        wishes.add((BrickShape::CUBE, BrickKey { coord: [1, 1, 1], ..key }), Urgency::Wanted);
        let bytes: Vec<_> = wishes.list.iter().map(|w| w.bytes / 2).collect();
        // Eight slices at once across x and y, because they need the same chunks.
        assert_eq!(bytes, [8 * 109 * 91, 8 * 91 * 91, 91 * 109, 91 * 109 * 27]);
    }

    #[test]
    fn a_chunk_at_the_edge_takes_all_of_its_memory_but_not_of_the_line() {
        let mut info = source(UVec3::new(800, 640, 20), &[UVec3::ONE, UVec3::new(4, 4, 1)]);
        for level in &mut info.levels {
            level.chunk = ChunkShape { x: 256, y: 256, z: 24, c: 2, t: 1 };
        }
        info.channels.resize(3, info.channels[0].clone());
        let limits = limits(512);
        let mut wishes = Wishes::new(Blocks { info: &info, limits: &limits });
        for (level, channel, [x, y]) in
            [(0, 0, [0, 0]), (0, 1, [3, 2]), (0, 2, [0, 0]), (1, 0, [0, 0])]
        {
            let key = BrickKey { time: 0, channel, level, coord: [x, y, 0] };
            wishes.add((BrickShape::planar(Axis::Z), key), Urgency::Wanted);
        }
        let of = |size: fn(&Wish) -> u64| wishes.list.iter().map(size).collect::<Vec<_>>();
        assert_eq!(of(|wish| wish.chunk_bytes / 2), [256 * 256 * 24 * 2; 4]);
        let line = [256 * 256 * 20 * 2, 32 * 128 * 20 * 2, 256 * 256 * 20, 200 * 160 * 20 * 2];
        assert_eq!(of(|wish| wish.line_bytes / 2), line);
    }

    /// However the file has them, and as large as a block may be.
    #[test]
    fn the_colours_of_a_picture_are_in_one_block() {
        let mut info = source(UVec3::splat(2048).with_z(1), &[UVec3::ONE]);
        info.semantics = Semantics::Rgb;
        info.voxel = VoxelType::U8;
        for (channels, chunk_c, answers) in [(3, 1, 3), (3, 2, 2), (3, 3, 1), (4, 4, 1)] {
            info.channels.resize(channels, info.channels[0].clone());
            info.levels[0].chunk = ChunkShape { x: 512, y: 512, z: 1, c: chunk_c, t: 1 };
            for (block_kib, side) in [(768, 512), (767, 256)] {
                let limits = Limits { block_bytes: block_kib << 10, ..limits(512) };
                let mut wishes = Wishes::new(Blocks { info: &info, limits: &limits });
                for channel in 0..3 {
                    let key = BrickKey { time: 0, channel, level: 0, coord: [0, 0, 0] };
                    wishes.add((BrickShape::planar(Axis::Z), key), Urgency::Wanted);
                }
                let [wish] = wishes.list.as_slice() else { panic!("{:?}", wishes.list) };
                assert_eq!((wish.answers, wish.bytes), (answers, 3 * side * 512));
                assert_eq!(wish.line_bytes, channels as u64 * 512 * 512);
            }
        }
    }

    #[test]
    fn a_block_is_as_urgent_as_its_most_urgent_brick() {
        let info = source(UVec3::splat(256), &[UVec3::ONE]);
        let limits = limits(512);
        let mut wishes = Wishes::new(Blocks { info: &info, limits: &limits });
        let brick = BrickShape::planar(Axis::Z);
        let key = |z| BrickKey { time: 0, channel: 0, level: 0, coord: [0, 0, z] };
        for (z, urgency) in [(3, Urgency::Ahead), (4, Urgency::Wanted), (5, Urgency::Passing)] {
            wishes.add((brick, key(z)), urgency);
        }
        let [wish] = wishes.list.as_slice() else { panic!("one block of 64 slices") };
        assert_eq!(wish.urgency, Urgency::Wanted);
    }

    #[test]
    fn blocks_that_need_the_same_chunks_say_so() {
        // Every chunk is a whole slice, as in most files from scanners.
        let mut info = source(UVec3::new(200, 200, 100), &[UVec3::ONE]);
        info.levels[0].chunk = ChunkShape { x: 200, y: 200, z: 1, c: 1, t: 1 };
        let limits = limits(512);
        let mut wishes = Wishes::new(Blocks { info: &info, limits: &limits });
        for (normal, coord) in [
            (Axis::X, [40, 0, 0]),
            (Axis::Y, [0, 80, 0]),
            (Axis::Z, [0, 0, 7]),
            (Axis::Z, [0, 0, 8]),
        ] {
            let key = BrickKey { time: 0, channel: 0, level: 0, coord };
            wishes.add((BrickShape::planar(normal), key), Urgency::Wanted);
        }
        let slice = 200 * 200 * 2;
        let bytes: Vec<_> = wishes.list.iter().map(|w| w.chunk_bytes).collect();
        assert_eq!(bytes, [100 * slice, 100 * slice, slice, slice]);
        let affinity: Vec<_> = wishes.list.iter().map(|w| w.affinity).collect();
        assert_eq!(affinity[0], affinity[1]);
        assert_ne!(affinity[2], affinity[3]);
    }

    /// The images are the chunks of level 0, and the others have the same samples.
    #[test]
    fn slices_across_x_and_y_need_only_the_chunks_for_them() {
        let mut info = source(UVec3::new(512, 512, 300), &[UVec3::ONE, UVec3::splat(2)]);
        for level in &mut info.levels {
            level.chunk = ChunkShape { x: 512, y: 512, z: 1, c: 1, t: 1 };
        }
        let info = with_flat_chunks(info);
        let limits = limits(512);
        let mut wishes = Wishes::new(Blocks { info: &info, limits: &limits });
        let key = BrickKey { time: 0, channel: 0, level: 0, coord: [0, 0, 0] };
        for brick in Axis::ALL.map(BrickShape::planar).into_iter().chain([BrickShape::CUBE]) {
            wishes.add((brick, key), Urgency::Wanted);
        }
        // Only level 0 has them.
        wishes.add((BrickShape::planar(Axis::X), BrickKey { level: 1, ..key }), Urgency::Wanted);
        let bytes: Vec<_> = wishes.list.iter().map(|wish| wish.line_bytes / 2).collect();
        let (flat, image) = (8 * 256 * 256, 512 * 512);
        assert_eq!(bytes, [flat, flat, image, 64 * image, 150 * 256 * 256]);
        assert_eq!(wishes.list[0].request.shape.bricks, UVec3::new(8, 1, 1), "all that is in it");
        // The worker that has the image has none of the others, though all of them are the first.
        let names = |name: fn(&Wish) -> u64| [0, 1, 2].map(|at| name(&wishes.list[at]));
        for [x, y, z] in [names(|wish| wish.chunk), names(|wish| wish.affinity)] {
            assert!(x != y && y != z && z != x);
        }
    }

    /// Such as the slices of a chunk, which can be read alone or all at once.
    #[test]
    fn pieces_of_a_chunk_cost_what_comes_with_them() {
        let mut info = source(UVec3::new(512, 512, 100), &[UVec3::ONE]);
        info.times = 10;
        info.levels[0].chunk = ChunkShape { x: 512, y: 512, z: 2, c: 1, t: 1 };
        info.levels[0].container = Some(ChunkShape { x: 512, y: 512, z: 32, c: 1, t: 2 });
        let limits = limits(512);
        let mut wishes = Wishes::new(Blocks { info: &info, limits: &limits });
        let planar = BrickShape::planar;
        for (brick, time, coord) in [
            (planar(Axis::Z), 0, [0, 0, 2]),
            (planar(Axis::Z), 1, [0, 0, 31]),
            (planar(Axis::Z), 0, [0, 0, 32]),
            (planar(Axis::X), 0, [40, 0, 0]),
            (BrickShape::CUBE, 0, [0, 0, 0]),
        ] {
            let key = BrickKey { time, channel: 0, level: 0, coord };
            wishes.add((brick, key), Urgency::Wanted);
        }
        let list = &wishes.list;
        let slice = 512 * 512 * 2;
        let bytes: Vec<_> = list.iter().map(|wish| wish.line_bytes).collect();
        assert_eq!(bytes, [2 * slice, 2 * slice, 2 * slice, 100 * slice, 64 * slice]);
        // A slab across x needs all pieces of a time point, half of what is in each chunk.
        let answers: Vec<_> = list.iter().map(|wish| wish.answers).collect();
        assert_eq!(answers, [1, 1, 1, 4, 2]);

        assert_ne!(list[0].chunk, list[1].chunk);
        assert_eq!(list[0].affinity, list[1].affinity);
        assert_ne!(list[0].affinity, list[2].affinity);
    }

    #[test]
    fn less_than_half_of_the_pieces_arrive_one_by_one() {
        let mut level = source(UVec3::new(512, 512, 100), &[UVec3::ONE]).levels[0];
        level.chunk = ChunkShape { x: 256, y: 256, z: 4, c: 1, t: 1 };
        let slices = |level: &Level, first, end| {
            answers(level, UVec3::new(0, 0, first), UVec3::new(200, 200, end))
        };
        assert_eq!(slices(&level, 0, 64), 16);
        level.container = Some(ChunkShape { x: 256, y: 256, z: 32, c: 1, t: 1 });
        assert_eq!(slices(&level, 0, 12), 3);
        assert_eq!(slices(&level, 0, 13), 1, "half of them");
        assert_eq!(slices(&level, 0, 64), 2);
        assert_eq!(slices(&level, 96, 100), 1, "the last chunk has nothing else in the picture");
        level.container = Some(ChunkShape { x: 256, y: 256, z: 32, c: 3, t: 1 });
        assert_eq!(slices(&level, 0, 64), 16, "a third of what is in them");
    }

    #[test]
    fn a_block_is_asked_for_once() {
        let mut info = source(UVec3::splat(512), &[UVec3::ONE]);
        info.levels[0].chunk = ChunkShape { x: 256, y: 256, z: 8, c: 1, t: 1 };
        let limits = limits(512);
        let mut wishes = Wishes::new(Blocks { info: &info, limits: &limits });
        let brick = |x, z| {
            let key = BrickKey { time: 0, channel: 0, level: 0, coord: [x, 0, z] };
            (BrickShape::planar(Axis::Z), key)
        };
        for z in 0..9 {
            wishes.add(brick(0, z), Urgency::Wanted);
        }
        wishes.add(brick(1, 0), Urgency::Ahead);
        let coords: Vec<_> = wishes.list.iter().map(|w| w.request.key.coord).collect();
        assert_eq!(coords, [[0, 0, 0], [0, 0, 1], [1, 0, 0]]);
        assert_eq!(wishes.list[0].bytes, 256 * 256 * 8 * 2);
        assert_eq!(wishes.list[0].chunk_bytes, 256 * 256 * 8 * 2);
        assert_eq!(wishes.list[2].urgency, Urgency::Ahead);
    }
}
