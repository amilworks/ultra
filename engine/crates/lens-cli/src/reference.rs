//! Draws with `lens-cpu`, the definition of the picture. It needs no GPU, and it is slow.
//!
//! The reference draws one level and leaves the choice to its caller. The camera and the level
//! are chosen here, once more and from the text of `docs/picture.md`, so that this picture
//! checks those choices of the engine too.

use std::{cell::RefCell, collections::HashMap, rc::Rc, time::Instant};

use anyhow::{Error, Result, anyhow};
use lens_core::{
    Axis, BlockRequest, BlockShape, BrickKey, BrickShape, BrickStats, LevelGeometry, SourceInfo,
    camera::{Extent, PlaneCamera, Viewpoint, VolumeCamera},
    color::Rgb,
    glam::{UVec2, UVec3},
    num,
    view::{Camera, Detail, Look, View},
};
use lens_cpu::{Samples, Shot};

use crate::{
    readers::Readers,
    render::{Drawn, milliseconds},
};

/// Room around a slice, as a part of its size. The engine leaves the same.
const MARGIN: f64 = 1.02;
/// Lengths that differ by up to 1 % count as equal.
const EQUAL: f64 = 0.99;
/// The most samples that are read, in bytes.
const MOST_BYTES: u64 = 2 << 30;
/// The largest block that is read at once, as in the engine.
const BLOCK_BYTES: u64 = 16 << 20;

/// Draws the picture that the engine should draw.
pub(crate) fn draw(
    info: &SourceInfo,
    view: &View,
    look: Look,
    size: UVec2,
    readers: &Readers<'_>,
    start: Instant,
) -> Result<Drawn> {
    let extent = Extent { logical: size.as_dvec2(), pixel_ratio: 1.0 };
    let (camera, scale) = camera(info, view, look, extent);
    let level = level(info, view, look, scale);
    let samples = Shelf::new(info, look, level, readers);
    let shot = Shot {
        info,
        samples: &samples,
        view,
        camera: &camera,
        extent,
        level,
        background: Rgb::BLACK,
        pending: Rgb::BLACK,
    };
    let picture = shot.render();
    let loaded = samples.loaded.into_inner();
    if let Some(problem) = loaded.problem {
        return Err(problem);
    }
    let exact = milliseconds(start);
    let (requests, bytes) = readers.traffic();
    Ok(Drawn {
        picture,
        level,
        has_gaps: loaded.has_gaps,
        is_limited: false,
        first: exact,
        exact,
        requests,
        bytes,
        gpu: None,
    })
}

/// The camera that shows everything, and the width of a pixel in world units.
fn camera(info: &SourceInfo, view: &View, look: Look, extent: Extent) -> (Camera, f64) {
    let (space, size) = (&info.space, info.size());
    match look.normal() {
        Some(normal) => {
            let layout = space.layout(normal, view.convention);
            let camera = PlaneCamera::fit(layout, space, size, extent, MARGIN);
            (Camera::Plane(camera), camera.scale)
        }
        None => {
            let camera = VolumeCamera::fit(space, size, extent, Viewpoint::Tilted, 1.0);
            (Camera::Volume(camera), camera.scale)
        }
    }
}

/// "Level" in `docs/picture.md`, for a slice and for a volume.
fn level(info: &SourceInfo, view: &View, look: Look, pixel: f64) -> u32 {
    // Samples of level 0, whose width is 1, under a pixel.
    let width = pixel / info.space.spacing();
    let is_fine = |level: &LevelGeometry, axis: Axis| {
        level.scale[axis.index()] * EQUAL <= width[axis.index()].max(1.0)
    };
    let levels = (0..).zip(info.levels.iter().map(|level| level.geometry));
    let best = match look.normal() {
        None if view.volume.detail == Detail::Full => None,
        None => levels.filter(|(_, level)| Axis::ALL.iter().all(|&a| is_fine(level, a))).last(),
        Some(normal) => {
            let axes = normal.others();
            let last = num::to_i32(info.size()[normal.index()]) - 1;
            let slice = num::nearest_sample(view.focus[normal.index()]).min(last).max(0);
            let fine: Vec<_> = levels
                .filter(|(_, level)| {
                    level.sample_at(normal, slice.into()).is_some()
                        && axes.iter().all(|&axis| is_fine(level, axis))
                })
                .collect();
            let keeps_slices = |level: &LevelGeometry| {
                level.scale[normal.index()] * EQUAL <= 1.0
                    && axes
                        .map(Axis::index)
                        .iter()
                        .all(|&a| width[a] * EQUAL <= 4.0 * level.scale[a])
            };
            let mut good = fine.iter().filter(|(_, level)| keeps_slices(level));
            // The samples of coarser levels are averages, which say little about a threshold.
            let best = if compares(info, view) { good.next() } else { good.next_back() };
            best.or(fine.last()).copied()
        }
    };
    best.map_or(0, |(number, _)| number)
}

/// Whether samples are compared with a threshold.
fn compares(info: &SourceInfo, view: &View) -> bool {
    view.channels.iter().any(|channel| {
        let known = info.channels.get(channel.channel as usize);
        let tone = known.and_then(|known| channel.tone(known.scale));
        tone.is_some_and(|tone| tone.window.is_threshold())
    })
}

/// The samples of a level. They are read when the reference asks for them, so that it says what
/// a picture needs.
struct Shelf<'a> {
    info: &'a SourceInfo,
    brick: BrickShape,
    block: BlockShape,
    readers: &'a Readers<'a>,
    loaded: RefCell<Loaded>,
}

#[derive(Default)]
struct Loaded {
    bricks: HashMap<BrickKey, Brick>,
    /// The one that was used last. The next sample is mostly in there too.
    last: Option<(BrickKey, Brick)>,
    bytes: u64,
    has_gaps: bool,
    /// Why nothing more is read.
    problem: Option<Error>,
}

/// A brick in the block that brought it.
#[derive(Clone)]
struct Brick {
    stats: BrickStats,
    block: Rc<Vec<u8>>,
    /// Where its samples begin, if they differ.
    start: usize,
}

impl Samples for Shelf<'_> {
    fn code(&self, level: u32, time: u32, channel: u32, index: UVec3) -> Option<f64> {
        let coord = index >> self.brick.log2();
        let key = BrickKey { time, channel, level, coord: coord.to_array() };
        let mut loaded = self.loaded.borrow_mut();
        if loaded.last.as_ref().is_none_or(|(last, _)| *last != key) {
            loaded.last = None;
            loaded.last = Some((key, self.brick(&mut loaded, key)?));
        }
        let (_, brick) = loaded.last.as_ref()?;
        if !brick.stats.is_stored() {
            return brick.stats.constant();
        }
        let inside = index - coord * self.brick.size();
        let [x, y, z] = self.brick.order().map(|axis| inside[axis.index()]);
        let size = self.brick.stored_size();
        let place = usize::try_from(x + size.x * (y + size.y * z)).ok()?;
        self.info.voxel.read(brick.block.get(brick.start..)?, place)
    }
}

impl<'a> Shelf<'a> {
    fn new(info: &'a SourceInfo, look: Look, level: u32, readers: &'a Readers<'a>) -> Self {
        let brick = look.normal().map_or(BrickShape::CUBE, BrickShape::planar);
        let voxel = info.voxel.size() as u64;
        let one = BlockShape { bricks: UVec3::ONE, channels: 1, times: 1 };
        let block = info
            .levels
            .get(level as usize)
            .map_or(one, |level| BlockShape::choose(brick, level.chunk, voxel, BLOCK_BYTES));
        Self { info, brick, block, readers, loaded: RefCell::default() }
    }

    /// Finds a brick, and reads its block if that has not been done.
    fn brick(&self, loaded: &mut Loaded, key: BrickKey) -> Option<Brick> {
        if loaded.problem.is_none() && !loaded.bricks.contains_key(&key) {
            loaded.problem = self.read(loaded, key).err();
        }
        let brick = loaded.bricks.get(&key).filter(|_| loaded.problem.is_none())?.clone();
        loaded.has_gaps |= brick.stats.absent;
        Some(brick)
    }

    fn read(&self, loaded: &mut Loaded, key: BrickKey) -> Result<()> {
        if loaded.bytes >= MOST_BYTES {
            return Err(anyhow!("the picture needs more than {} MiB of samples", MOST_BYTES >> 20));
        }
        let request =
            BlockRequest { brick: self.brick, shape: self.block, key: self.block.block_of(key) };
        let block = self.readers.block(request)?;
        loaded.bytes += block.data.len() as u64;
        let data = Rc::new(block.data);
        let size = usize::try_from(self.brick.bytes(self.info.voxel))?;
        let mut start = 0;
        for (key, stats) in block.bricks {
            loaded.bricks.insert(key, Brick { stats, block: Rc::clone(&data), start });
            start += if stats.is_stored() { size } else { 0 };
        }
        Ok(())
    }
}
