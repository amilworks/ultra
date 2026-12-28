//! What a viewport shows: the level that suits its pixels, and the bricks in sight.

mod plane;
mod volume;

use std::collections::BTreeMap;

use lens_core::{BrickShape, LevelGeometry, SourceInfo, glam::UVec3, num};

pub(crate) use plane::PlaneSight;
pub(crate) use volume::VolumeSight;

/// Sizes this close count as equal. Pyramids often round their last block, which
/// makes a factor of 2 into 2.003.
const NEARLY: f64 = 0.99;

/// The most entries of a page table for one level and channel. A volume that is seen
/// diagonally through a narrow opening has few bricks in sight, but a large box around them.
const MAX_WINDOW: u64 = 1 << 16;

/// A box of bricks in one level's grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BrickBox {
    pub(crate) min: UVec3,
    pub(crate) dims: UVec3,
}

impl BrickBox {
    pub(crate) fn count(self) -> u64 {
        num::volume(self.dims)
    }

    /// All bricks, x fastest.
    pub(crate) fn bricks(self) -> impl Iterator<Item = UVec3> {
        let Self { min, dims } = self;
        (0..dims.z).flat_map(move |z| {
            (0..dims.y).flat_map(move |y| (0..dims.x).map(move |x| min + UVec3::new(x, y, z)))
        })
    }

    /// The bricks that hold the samples `first..=last`.
    fn holding(first: UVec3, last: UVec3, brick: BrickShape) -> Self {
        let shift = brick.log2();
        let min = first >> shift;
        Self { min, dims: (last >> shift) - min + UVec3::ONE }
    }

    /// The smallest box around some bricks.
    pub(crate) fn around(bricks: &[UVec3]) -> Self {
        let min = bricks.iter().copied().fold(UVec3::MAX, UVec3::min);
        let max = bricks.iter().copied().fold(UVec3::ZERO, UVec3::max);
        if bricks.is_empty() { Self::default() } else { Self { min, dims: max - min + 1 } }
    }

    /// The place of a brick in it, x fastest. `None` for one that lies outside.
    pub(crate) fn index(self, brick: UVec3) -> Option<usize> {
        let at = UVec3::new(
            brick.x.checked_sub(self.min.x)?,
            brick.y.checked_sub(self.min.y)?,
            brick.z.checked_sub(self.min.z)?,
        );
        let index = (at.z as usize * self.dims.y as usize + at.y as usize) * self.dims.x as usize;
        at.cmplt(self.dims).all().then_some(index + at.x as usize)
    }
}

/// What a viewport sees of one level.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct InSight {
    pub(crate) level: u32,
    /// From the middle of the viewport outwards.
    pub(crate) bricks: Vec<UVec3>,
    /// The box around the bricks.
    pub(crate) window: BrickBox,
    /// The level has more bricks than there is room for, but most of them take no memory. Nobody
    /// knows which ones before they arrive, so only so many may be missing at the same time.
    pub(crate) sparse: Option<u64>,
}

/// The levels a viewport reads.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Choice {
    /// From the wanted level to the coarsest. Empty if there is nothing to see.
    pub(crate) levels: Vec<InSight>,
    /// The one that suits the pixels, whether it fits into memory or not.
    pub(crate) best: Option<u32>,
    /// Bricks of the only possible level that do not fit either.
    pub(crate) left_out: u64,
    /// A few bricks of a finer level. They tell whether most of it takes no memory.
    pub(crate) sample: Option<InSight>,
    /// Whether the level in between is left out, because it does not pay.
    pub(crate) is_straight: bool,
    /// Whether this is level 0 only because it is less to load than the best one.
    pub(crate) is_lighter: bool,
    /// Whether the wanted level is the first thing to see, and no other one is loaded. All levels of a
    /// video are made from the same decoded picture, so a coarse one would come no sooner.
    pub(crate) is_at_once: bool,
}

impl Choice {
    /// Whether a finer level would suit the pixels, but does not fit into memory.
    pub(crate) fn is_limited(&self) -> bool {
        let is_coarser = |wanted: &InSight| Some(wanted.level) > self.best;
        self.left_out > 0 || self.levels.first().map_or(self.best.is_some(), is_coarser)
    }

    /// Whether it is finer than its size allows, or may become so.
    pub(crate) fn is_refined(&self) -> bool {
        self.sample.is_some() || self.levels.first().is_some_and(|seen| seen.sparse.is_some())
    }

    /// The level that is loaded first.
    pub(crate) fn first(&self) -> Option<&InSight> {
        if self.is_at_once { self.levels.first() } else { self.levels.last() }
    }

    /// The levels that are loaded, in this order, without a sample. The others are read if they
    /// happen to be there.
    pub(crate) fn loaded(&self) -> impl Iterator<Item = (Purpose, &InSight)> {
        let sparse = self.levels.iter().take_while(|seen| seen.sparse.is_some()).count();
        let (sparse, others) = self.levels.split_at(sparse);
        stages(if self.is_at_once { others.len().min(1) } else { others.len() })
            .filter(|(purpose, _)| !self.is_straight || *purpose != Purpose::Preview)
            .filter_map(|(purpose, at)| Some((purpose, others.get(at)?)))
            .chain(sparse.iter().rev().map(|seen| (Purpose::Sparse, seen)))
    }
}

/// What a level is loaded for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Purpose {
    /// Something to see at once.
    First,
    /// Something better, if the wanted level is far away.
    Preview,
    /// What the view asks for, as far as all of it fits into memory.
    Wanted,
    /// Something finer that fits only if most of it takes no memory.
    Sparse,
}

/// The order in which a viewport's levels are loaded, given how many there are from the
/// wanted one to the coarsest.
pub(crate) fn stages(levels: usize) -> impl Iterator<Item = (Purpose, usize)> {
    let last = levels.saturating_sub(1);
    let first = (levels > 0).then_some((Purpose::First, last));
    let preview = (last > 2).then_some((Purpose::Preview, 2));
    let wanted = (last > 0).then_some((Purpose::Wanted, 0));
    first.into_iter().chain(preview).chain(wanted)
}

/// What a viewport sees through its camera.
#[derive(Debug)]
pub(crate) enum Sight<'a> {
    Plane(PlaneSight<'a>),
    Volume(VolumeSight<'a>),
}

impl<'a> Sight<'a> {
    fn info(&self) -> &'a SourceInfo {
        match self {
            Self::Plane(sight) => sight.info,
            Self::Volume(sight) => sight.info,
        }
    }

    /// The bricks of a level in sight, in any order. `None` if there are more than `limit`, or if
    /// they are too far apart for a page table.
    pub(crate) fn find(&self, level: u32, brick: BrickShape, limit: u64) -> Option<InSight> {
        let geometry = &self.info().levels.get(level as usize)?.geometry;
        let (bricks, window): (Vec<_>, _) = match self {
            Self::Plane(sight) => {
                let window = sight.bricks(geometry, brick);
                if window.count() > limit.min(MAX_WINDOW) {
                    return None;
                }
                (window.bricks().collect(), window)
            }
            Self::Volume(sight) => {
                let bricks = sight.bricks(geometry, brick, limit)?;
                let window = BrickBox::around(&bricks);
                if window.count() > MAX_WINDOW {
                    return None;
                }
                (bricks, window)
            }
        };
        Some(InSight { level, bricks, window, sparse: None })
    }

    /// Puts bricks in their order, from the middle of the viewport outwards.
    pub(crate) fn sort(&self, brick: BrickShape, InSight { level, bricks, .. }: &mut InSight) {
        let distance = |coord| (self.distance(*level, brick, coord), coord);
        let mut far: Vec<_> = bricks.drain(..).map(distance).collect();
        far.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        bricks.extend(far.into_iter().map(|(_, coord)| coord));
    }

    /// The bricks of a level in sight. `None` as for [`find`](Self::find).
    fn bricks(&self, level: u32, brick: BrickShape, limit: u64) -> Option<InSight> {
        let mut seen = self.find(level, brick, limit)?;
        self.sort(brick, &mut seen);
        Some(seen)
    }

    /// Distance of a brick from the middle of the viewport; 1 is the edge.
    fn distance(&self, level: u32, brick: BrickShape, coord: UVec3) -> f64 {
        let Some(level) = self.info().levels.get(level as usize) else { return f64::MAX };
        let size = brick.size().as_dvec3();
        let center = level.geometry.to_base((coord.as_dvec3() + 0.5) * size - 0.5);
        match self {
            Self::Plane(sight) => sight.distance(center),
            Self::Volume(sight) => sight.distance(center),
        }
    }

    /// Chooses the levels to read, so that all that is loaded of them is at most `room`
    /// bricks per channel. The best `coarser` ones are left out, but never the last one. With
    /// `None` it may be level 0 instead of the best one, if that is less to load.
    pub(crate) fn choose(&self, brick: BrickShape, room: u64, coarser: Option<usize>) -> Choice {
        let levels: Vec<(u32, LevelGeometry)> = (0..)
            .zip(&self.info().levels)
            .map(|(number, level)| (number, level.geometry))
            .filter(|(_, level)| match self {
                Self::Plane(sight) => sight.slices(level).is_some(),
                Self::Volume(_) => true,
            })
            .collect();
        let geometries: Vec<_> = levels.iter().map(|(_, geometry)| *geometry).collect();
        let mut candidates = match self {
            Self::Plane(sight) => sight.candidates(&geometries),
            Self::Volume(sight) => sight.candidates(&geometries),
        };
        candidates.drain(..coarser.unwrap_or(0).min(candidates.len().saturating_sub(1)));
        let numbers: Vec<u32> = levels.iter().map(|(number, _)| *number).collect();
        let best = candidates.first().and_then(|&at| numbers.get(at)).copied();
        let base = match self {
            Self::Plane(sight) if coarser.is_none() => {
                best.filter(|best| *best > 0 && sight.prefers_base(*best, brick)).map(|_| 0)
            }
            _ => None,
        };

        let mut seen: BTreeMap<u32, Option<InSight>> = BTreeMap::new();
        for wanted in base.into_iter().chain(candidates) {
            let below = numbers.get(wanted..).unwrap_or_default();
            let mut needed = 0;
            let fits = stages(below.len()).filter_map(|(_, at)| below.get(at)).all(|&level| {
                let seen = seen.entry(level).or_insert_with(|| self.bricks(level, brick, room));
                needed +=
                    seen.as_ref().map_or(u64::MAX, |seen| seen.bricks.len() as u64).min(room + 1);
                needed <= room
            });
            if fits {
                let levels: Vec<InSight> = below
                    .iter()
                    .filter_map(|&level| {
                        let known = seen.remove(&level).flatten();
                        known.or_else(|| self.bricks(level, brick, u64::MAX))
                    })
                    .collect();
                let is_straight = match self {
                    Self::Plane(sight) => sight.is_straight(&levels, brick),
                    Self::Volume(_) => false,
                };
                let is_at_once = self.info().is_film;
                // The first level of a video is as quick as any other.
                let is_lighter =
                    !is_at_once && levels.first().is_some_and(|seen| Some(seen.level) < best);
                let rest = Choice::default();
                return Choice { levels, best, is_straight, is_lighter, is_at_once, ..rest };
            }
        }

        // Not even the coarsest one fits. The middle of the picture is worth most.
        let Some(mut seen) = numbers.last().and_then(|&l| self.bricks(l, brick, u64::MAX)) else {
            return Choice { best, ..Choice::default() };
        };
        let left_out = (seen.bricks.len() as u64).saturating_sub(room);
        seen.bricks.truncate(usize::try_from(room).unwrap_or(usize::MAX));
        seen.window = BrickBox::around(&seen.bricks);
        Choice { levels: vec![seen], best, left_out, ..Choice::default() }
    }
}

/// Whether no finer level has finer samples along this axis.
fn is_finest(level: &LevelGeometry, finest: &LevelGeometry, axis: usize) -> bool {
    level.scale[axis] * NEARLY <= finest.scale[axis]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn something_to_see_comes_first_and_the_wanted_level_last() {
        let order = |levels| stages(levels).map(|(_, at)| at).collect::<Vec<_>>();
        assert_eq!(order(0), [0; 0]);
        assert_eq!(order(1), [0]);
        assert_eq!(order(2), [1, 0]);
        assert_eq!(order(3), [2, 0]);
        assert_eq!(order(6), [5, 2, 0]);
    }

    #[test]
    fn sparse_levels_come_after_all_that_fits() {
        let seen =
            |level| InSight { level, sparse: (level < 2).then_some(9), ..InSight::default() };
        // The bricks of a sample are some of those of a level. Nobody counts them twice.
        let levels = (0..6).map(seen).collect();
        let choice = Choice { levels, sample: Some(seen(0)), ..Choice::default() };
        let order: Vec<_> = choice.loaded().map(|(_, seen)| seen.level).collect();
        assert_eq!(order, [5, 4, 2, 1, 0]);
    }

    #[test]
    fn a_box_around_bricks_holds_them_all() {
        assert_eq!(BrickBox::around(&[]), BrickBox::default());
        let bricks = [UVec3::new(3, 1, 7), UVec3::new(1, 4, 7)];
        let expected = BrickBox { min: UVec3::new(1, 1, 7), dims: UVec3::new(3, 4, 1) };
        assert_eq!(BrickBox::around(&bricks), expected);
    }
}
