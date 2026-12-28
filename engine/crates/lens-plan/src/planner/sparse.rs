//! How a volume that is mostly empty is shown finer than its size allows.
//!
//! A brick with a single value takes no memory. Which ones these are is not known before they
//! arrive, so [`Sight::choose`](crate::sight::Sight::choose) counts all of them. Then this finds
//! out whether a finer level fits all the same.
//!
//! - Where a part of a brick varies, the finer brick below it does, too: an average of equal values
//!   is the same value. So the level that is there tells which finer bricks take memory for sure.
//! - It does not show small things. How many there are is guessed from a sample: a few blocks of
//!   the finer level that look empty from afar.
//!
//! A level is taken if three quarters of the memory are enough for what is guessed. It is given up
//! only if all of the memory is not enough. So it does not come and go.
//!
//! It is loaded only while nobody waits for anything else, and the next time point of somebody who
//! goes through time keeps its room.

use std::rc::Rc;

use lens_core::{
    BrickShape, LevelGeometry,
    glam::{DVec3, UVec3},
    num,
};

use crate::{
    atlas::{Atlas, BrickId},
    blocks::Blocks,
    loading::Loader,
    moments::Moment,
    quick::hash,
    scene::Scene,
    sight::{BrickBox, Choice, InSight, Purpose},
};

/// All of a level is loaded, whether it takes memory or not. So it may have at most so many times
/// as many bricks as there is room for,
const TIMES: u64 = 8;
/// and so many in all channels, because every plan looks at each of them.
const MOST: u64 = 1 << 13;
/// The bricks of a sample, if its blocks are neither small nor large,
const SAMPLE: u64 = 128;
/// and how many blocks it has, at least and at most.
const BLOCKS: (u64, u64) = (8, 32);

/// What is known about bricks.
#[derive(Clone, Copy, Debug)]
pub(super) struct Known<'a> {
    pub(super) atlas: &'a Atlas,
    pub(super) loader: &'a Loader,
    pub(super) blocks: Blocks<'a>,
    /// The level that every volume shows, by the number of the viewport.
    pub(super) shown: &'a [(u32, u32)],
    /// The next time point of somebody who goes through time.
    pub(super) next: Option<Moment>,
}

/// How many bricks take memory, as far as that is known.
#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    /// Those that are there and do,
    there: u64,
    /// those that are not there and will,
    coming: u64,
    /// those of which nobody knows,
    unknown: u64,
    /// and all of them, with those that do not.
    all: u64,
}

impl Tally {
    /// Counts a brick. It `varies` if a coarser one says so.
    fn add(&mut self, known: &Known<'_>, id: &BrickId, varies: bool) {
        let Known { atlas, loader, blocks, .. } = known;
        // It will not arrive, but there is a claim for it like for all that are missing.
        let is_broken = || !loader.is_well() && loader.is_broken(&blocks.block_of(*id));
        self.all += 1;
        match atlas.get(id) {
            Some(brick) => self.there += u64::from(brick.takes_memory()),
            None if varies || atlas.is_gone(id) || is_broken() => self.coming += 1,
            None => self.unknown += 1,
        }
    }

    /// Counts the levels that a viewport loads for one of these purposes.
    fn of(scene: &Scene<'_>, known: &Known<'_>, is_meant: impl Fn(Purpose) -> bool) -> Self {
        let mut tally = Self::default();
        for (_, seen) in scene.choice.loaded().filter(|(purpose, _)| is_meant(*purpose)) {
            scene.every_id(seen).for_each(|id| tally.add(known, &id, false));
        }
        tally
    }

    fn sure(self) -> u64 {
        self.there + self.coming
    }
}

/// Which bricks of a finer level lie below a part of the present one that varies.
#[derive(Debug)]
struct Varied {
    /// The box of the finer bricks.
    window: BrickBox,
    /// One entry for each of them, one channel after the other.
    marks: Vec<bool>,
}

impl Varied {
    fn below(scene: &Scene<'_>, atlas: &Atlas, present: &InSight, finer: &InSight) -> Self {
        let channels = &scene.subject.view.channels;
        let window = finer.window;
        let bricks = usize::try_from(window.count()).unwrap_or(0);
        let mut marks = vec![false; bricks * channels.len()];
        let levels = (scene.geometry(present.level), scene.geometry(finer.level));
        // Halves of bricks along each axis, counted from the first one in sight.
        let first = present.window.min * 2;
        let below = [0, 1, 2].map(|axis| -> Vec<Option<u32>> {
            let halves = first[axis]..first[axis] + present.window.dims[axis] * 2;
            halves.map(|half| brick_below(levels, scene.brick, axis, half)).collect()
        });
        for (number, channel) in channels.iter().enumerate() {
            for &coord in &present.bricks {
                let brick = atlas.get(&scene.id(channel.channel, present.level, coord));
                let parts = brick.map_or(0, |brick| brick.stats.parts);
                for part in (0..8).filter(|part| parts >> part & 1 == 1) {
                    let half = coord * 2 - first + (UVec3::new(part, part >> 1, part >> 2) & 1);
                    let at = |axis: usize| *below[axis].get(half[axis] as usize)?;
                    let (Some(x), Some(y), Some(z)) = (at(0), at(1), at(2)) else { continue };
                    let place = window.index(UVec3::new(x, y, z));
                    if let Some(mark) = place.and_then(|i| marks.get_mut(number * bricks + i)) {
                        *mark = true;
                    }
                }
            }
        }
        Self { window, marks }
    }

    /// Whether this brick does in the channel with this number.
    fn has(&self, number: usize, coord: UVec3) -> bool {
        let bricks = usize::try_from(self.window.count()).unwrap_or(0);
        let place = self.window.index(coord).map(|i| number * bricks + i);
        place.and_then(|i| self.marks.get(i)).is_some_and(|mark| *mark)
    }
}

/// The finer brick below half a coarser one, along an axis. `None` if there are several, because
/// nobody can tell which of them varies.
fn brick_below(
    (coarse, fine): (LevelGeometry, LevelGeometry),
    brick: BrickShape,
    axis: usize,
    half: u32,
) -> Option<u32> {
    let edge = f64::from(brick.size()[axis]);
    let first = f64::from(half) * edge / 2.0;
    let last = (first + edge / 2.0).min(coarse.size[axis].into()) - 1.0;
    let at = |sample: f64| fine.from_base(coarse.to_base(DVec3::splat(sample)))[axis];
    let (first, last) = (at(first), at(last));
    let below = (f64::midpoint(first, last) / edge).floor();
    // Files round the sizes of levels, so it may seem to reach nearly a coarse sample further.
    let more = (coarse.scale[axis] / fine.scale[axis] + 1.0) / 2.0;
    let holds = first > below * edge - more && last < (below + 1.0) * edge - 1.0 + more;
    holds.then(|| num::to_u32(num::floor_i32(below)))
}

/// Shows a volume finer if that fits into `room` bricks, in all channels together.
pub(super) fn refine(scene: &mut Scene<'_>, known: &Known<'_>, room: u64) {
    while let Some(choice) = finer(scene, known, room) {
        let is_finer = choice.levels.len() > scene.choice.levels.len();
        scene.choice = Rc::new(choice);
        // All that is new is a sample.
        if !is_finer {
            break;
        }
    }
}

/// What the next finer level would be like, or the sample that has to arrive before anybody can say
/// so. `None` if it does not fit, or if no finer one would suit the pixels.
fn finer(scene: &Scene<'_>, known: &Known<'_>, room: u64) -> Option<Choice> {
    let choice = &*scene.choice;
    let present = choice.levels.first().filter(|_| choice.left_out == 0 && choice.is_limited())?;
    let level = present.level.checked_sub(1)?;
    let channels = &scene.subject.view.channels;
    let count = channels.len().max(1) as u64;
    let limit = room.saturating_mul(TIMES).min(MOST) / count;
    let mut finer = scene.sight.find(level, scene.brick, limit)?;

    // At another moment, or with another channel, nothing is known about the level that is shown.
    // It stays until that speaks against it.
    let mut shown = known.shown.iter();
    let is_shown = shown.any(|(id, shown)| *id == scene.viewport.id && *shown <= level);
    let beside = Tally::of(scene, known, |_| true);
    if !is_shown && beside.unknown > 0 {
        return None;
    }
    let is_there = |id: &BrickId| known.atlas.get(id).is_some();
    let next = known.next.map(|moment| scene.at(moment, is_there));
    let fits = |purpose| purpose != Purpose::Sparse;
    let next = next.map(|next| Tally::of(&next, known, fits)).unwrap_or_default();
    let kept = beside.sure() + next.sure();

    let enough = if is_shown { room } else { room / 4 * 3 };
    let varied = Varied::below(scene, known.atlas, present, &finer);
    let mut found = Tally::default();
    // How many of them vary for sure.
    let mut seen = 0;
    for &coord in &finer.bricks {
        for (number, channel) in channels.iter().enumerate() {
            let is_seen = varied.has(number, coord);
            found.add(known, &scene.id(channel.channel, level, coord), is_seen);
            seen += u64::from(is_seen);
        }
        if kept + found.sure() > enough {
            return None;
        }
    }
    // There has to be room for one of those that nobody knows, or they never arrive.
    if kept + found.sure() + found.unknown.min(1) > enough {
        return None;
    }
    // What has to arrive before anything else of the level is asked for.
    let mut asked = None;
    if found.unknown > 0 && beside.unknown == 0 {
        let sample = sample(scene, known, (&finer, &varied), room);
        let mut looked = Tally::default();
        for &coord in &sample.bricks {
            let channels = channels.iter().enumerate();
            for (_, channel) in channels.filter(|(number, _)| !varied.has(*number, coord)) {
                looked.add(known, &scene.id(channel.channel, level, coord), false);
            }
        }
        // How many there are if as many of the others are full as in the sample. One more on both
        // sides: nobody can be sure that there are none. What else arrives changes nothing: the
        // middle comes first, and may be fuller than the rest.
        if looked.unknown == 0 {
            let others = found.all - seen;
            let guess = seen + (others * (looked.sure() + 1)).div_ceil(looked.all + 1);
            if kept + guess > enough {
                return None;
            }
        } else if is_shown {
            asked = Some(sample);
        } else {
            return Some(Choice { sample: Some(sample), ..choice.clone() });
        }
    }

    scene.sight.sort(scene.brick, &mut finer);
    // Those that vary come first.
    let varies = |coord: &UVec3| (0..channels.len()).any(|number| varied.has(number, *coord));
    let (first, others): (Vec<_>, Vec<_>) = finer.bricks.into_iter().partition(varies);
    finer.bricks = first.into_iter().chain(others).collect();
    // Those that are sure have their room. The others get what the next time point leaves, but at
    // least one at a time: some of that may never arrive, and this level would never be complete.
    let spare = (room - kept - found.sure()).saturating_sub(next.unknown).max(1);
    let is_early = beside.unknown > 0 || asked.is_some();
    finer.sparse = Some(if is_early { 0 } else { found.coming + spare });
    let levels = [finer].into_iter().chain(choice.levels.iter().cloned()).collect();
    let sample = asked.or_else(|| choice.sample.clone());
    Some(Choice { levels, best: choice.best, sample, ..Choice::default() })
}

/// Bricks of a level that tell how much of it varies although nothing says so: those of some
/// blocks, in all channels.
fn sample(
    scene: &Scene<'_>,
    known: &Known<'_>,
    (finer, varied): (&InSight, &Varied),
    room: u64,
) -> InSight {
    let channels = scene.subject.view.channels.len();
    let size = known.blocks.shape(scene.brick, finer.level).bricks;
    let bricks = num::volume(size) * channels as u64;
    let (least, most) = BLOCKS;
    let count = (SAMPLE / bricks).clamp(least, most).min(room / 4 / bricks);
    let is_open = |coord: &&UVec3| (0..channels).any(|number| !varied.has(number, **coord));
    let block_of = |coord: &UVec3| {
        let block = (*coord / size).to_array();
        (hash(block), block)
    };
    // The first ones in the order of their hashes: always the same, wherever they are.
    let mut blocks = Vec::new();
    for block in finer.bricks.iter().filter(is_open).map(block_of) {
        if let Err(place) = blocks.binary_search(&block) {
            blocks.insert(place, block);
            blocks.truncate(usize::try_from(count).unwrap_or(usize::MAX));
        }
    }
    let is_in = |coord: &UVec3| blocks.binary_search(&block_of(coord)).is_ok();
    let bricks: Vec<UVec3> = finer.bricks.iter().copied().filter(is_in).collect();
    let window = BrickBox::around(&bricks);
    InSight { level: finer.level, bricks, window, sparse: None }
}

#[cfg(test)]
mod tests {
    use lens_core::{
        BrickKey, BrickStats, VoxelType,
        camera::{Viewpoint, VolumeCamera},
        view::{Camera, Look},
    };
    use proptest::prelude::*;

    use super::*;
    use crate::{
        cameras::Subject,
        frame::AtlasSpec,
        moments::Moment,
        testing::{extent, look_at, source},
    };

    /// The samples of a level, x fastest.
    struct Samples {
        size: UVec3,
        values: Vec<u8>,
    }

    impl Samples {
        fn new(size: UVec3, value: impl Fn(UVec3) -> u8) -> Self {
            let place = |i| UVec3::new(i % size.x, i / size.x % size.y, i / size.x / size.y);
            Self { size, values: (0..size.element_product()).map(place).map(value).collect() }
        }

        /// What a box has of them.
        fn of(&self, first: UVec3, size: UVec3) -> Vec<u8> {
            let end = (first + size).min(self.size);
            let rows = (first.z..end.z).flat_map(|z| (first.y..end.y).map(move |y| (y, z)));
            let places = rows.flat_map(|(y, z)| (first.x..end.x).map(move |x| (x, y, z)));
            let index = |(x, y, z)| ((z * self.size.y + y) * self.size.x + x) as usize;
            places.map(|place| self.values[index(place)]).collect()
        }

        fn varies(&self, first: UVec3, size: UVec3) -> bool {
            let values = self.of(first, size);
            values.iter().any(|value| *value != values[0])
        }

        /// A coarser level of so many samples: averages of blocks, or their most frequent values.
        fn reduced(&self, size: UVec3, factor: UVec3, is_mode: bool) -> Self {
            Self::new(size, |at| {
                let values = self.of(at * factor, factor);
                let count = |value: u8| values.iter().filter(|other| **other == value).count();
                let sum: usize = values.iter().map(|value| usize::from(*value)).sum();
                if is_mode {
                    values.iter().copied().max_by_key(|value| count(*value)).unwrap()
                } else {
                    u8::try_from(sum / values.len()).unwrap()
                }
            })
        }

        /// Which eighths of a brick vary.
        fn parts(&self, brick: UVec3) -> u8 {
            let half = |part: u32| brick * 8 + (UVec3::new(part, part >> 1, part >> 2) & 1) * 4;
            let varies = |part: &u32| self.varies(half(*part), UVec3::splat(4));
            (0..8).filter(varies).map(|part| 1 << part).sum()
        }
    }

    proptest! {
        /// Of blocks of 4³ samples, some are empty, some have another value, and some vary. What a
        /// coarser level tells about bricks of 8³ is never wrong, and it is all that it can tell.
        /// Some files leave out the last samples, and then their levels have odd scales.
        #[test]
        fn what_varies_from_afar_varies_from_near(
            size in (1_u32..41, 1_u32..41, 1_u32..41), logs in (0_u32..3, 0_u32..3, 0_u32..3),
            is_mode: bool, is_cropped: bool, zoom in 0.1_f64..1.2, seed: u64,
        ) {
            let (size, brick) = (UVec3::from(size), BrickShape::from_log2(3, 3, 3).unwrap());
            let factor = UVec3::ONE << UVec3::from(logs);
            let mut info = source(size, &[UVec3::ONE, factor]);
            info.channels.resize(2, info.channels[0].clone());
            let near = [0_u64, 1].map(|channel| {
                Samples::new(size, |at| {
                    let block = hash(((at / 4).to_array(), channel, seed));
                    let noise = hash((at.to_array(), channel, seed));
                    [0, 0, 0, 200, u8::try_from(noise % 256).unwrap()][(block % 5) as usize]
                })
            });
            let coarse = &mut info.levels[1].geometry;
            if is_cropped {
                coarse.size = (size / factor).max(UVec3::ONE);
                coarse.scale = size.as_dvec3() / coarse.size.as_dvec3();
                coarse.offset = (coarse.scale - 1.0) / 2.0;
            }
            let far = near.each_ref().map(|level| level.reduced(coarse.size, factor, is_mode));

            let mut atlas = Atlas::new(AtlasSpec { pages: UVec3::ONE, voxel: VoxelType::U8 });
            let grid = brick.grid(info.levels[1].geometry.size);
            for (channel, samples) in (0..).zip(&far) {
                let Samples { values: bricks, .. } = Samples::new(grid, |at| samples.parts(at));
                for (i, parts) in (0..).zip(bricks) {
                    let coord = [i % grid.x, i / grid.x % grid.y, i / grid.x / grid.y];
                    let key = BrickKey { time: 0, channel, level: 1, coord };
                    let range = Some((0.0, 1.0));
                    let stats = BrickStats { range, has_missing: false, absent: false, parts };
                    atlas.arrive((brick, key), stats);
                }
            }

            let (view, stage) = look_at(&info, &[Look::Volume]);
            let subject = Subject { info: &info, view: &view, stage: &stage };
            let screen = extent(400.0, 300.0);
            let camera = VolumeCamera::fit(&info.space, size, screen, Viewpoint::Front, 1.0);
            let camera = Camera::Volume(VolumeCamera { scale: camera.scale * zoom, ..camera });
            let moment = Moment::of(&info, &view);
            let scene =
                Scene::new(subject, &stage.viewports[0], camera, moment, (brick, 1 << 20)).unwrap();
            let [present, finer] =
                [1, 0].map(|level| scene.sight.find(level, brick, 1 << 20).unwrap());
            let varied = Varied::below(&scene, &atlas, &present, &finer);
            let bricks = finer.bricks.iter().flat_map(|coord| [(0, *coord), (1, *coord)]);
            for (number, coord) in bricks {
                let is_known = varied.has(number, coord);
                prop_assert!(!is_known || near[number].varies(coord * 8, UVec3::splat(8)));
                // The eighths of coarser bricks that lie over nothing but this one.
                let mut eighths = (0..8).map(|i| {
                    let first = coord * 8 / factor / 4 + (UVec3::new(i, i >> 1, i >> 2) & 1);
                    (first * 4, (first * 4 + 4).min(far[number].size))
                });
                let expected = eighths.any(|(first, end)| {
                    let last = (end * factor).min(size) - 1;
                    first.cmplt(end).all()
                        && first * factor / 8 == coord
                        && last / 8 == coord
                        && far[number].varies(first, UVec3::splat(4))
                });
                let is_odd = is_cropped && factor.max_element() > 2;
                prop_assert!(is_odd || is_known == expected);
            }
        }
    }
}
