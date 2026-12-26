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
    fn bricks(self) -> impl Iterator<Item = UVec3> {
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
    fn around(bricks: &[UVec3]) -> Self {
        let min = bricks.iter().copied().fold(UVec3::MAX, UVec3::min);
        let max = bricks.iter().copied().fold(UVec3::ZERO, UVec3::max);
        if bricks.is_empty() { Self::default() } else { Self { min, dims: max - min + 1 } }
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
}

/// The levels a viewport reads.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Choice {
    /// From the wanted level to the coarsest. Empty if there is nothing to see.
    pub(crate) levels: Vec<InSight>,
    /// Whether a finer level would suit the pixels, but does not fit into memory.
    pub(crate) limited: bool,
    /// Bricks of the only possible level that do not fit either.
    pub(crate) left_out: u64,
}

impl Choice {
    /// The levels that are loaded, in this order. The others are read if they happen to be there.
    pub(crate) fn loaded(&self) -> impl Iterator<Item = (Purpose, &InSight)> {
        stages(self.levels.len()).filter_map(|(purpose, at)| Some((purpose, self.levels.get(at)?)))
    }
}

/// What a level is loaded for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Purpose {
    /// Something to see at once.
    First,
    /// Something better, if the wanted level is far away.
    Preview,
    /// What the view asks for.
    Wanted,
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

    /// The bricks of a level in sight. `None` if there are more than `limit`, or if they are too
    /// far apart for a page table.
    fn bricks(&self, level: u32, brick: BrickShape, limit: u64) -> Option<InSight> {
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
        let distance = |coord| self.distance(level, brick, coord);
        let mut bricks: Vec<_> = bricks.into_iter().map(|at| (distance(at), at)).collect();
        bricks.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        let bricks = bricks.into_iter().map(|(_, coord)| coord).collect();
        Some(InSight { level, bricks, window })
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
    /// bricks per channel. The best `coarser` ones are left out, but never the last one.
    pub(crate) fn choose(&self, brick: BrickShape, room: u64, coarser: usize) -> Choice {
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
        candidates.drain(..coarser.min(candidates.len().saturating_sub(1)));
        let numbers: Vec<u32> = levels.iter().map(|(number, _)| *number).collect();

        let mut seen: BTreeMap<u32, Option<InSight>> = BTreeMap::new();
        for wanted in &candidates {
            let below = numbers.get(*wanted..).unwrap_or_default();
            let mut needed = 0;
            let fits = stages(below.len()).filter_map(|(_, at)| below.get(at)).all(|&level| {
                let seen = seen.entry(level).or_insert_with(|| self.bricks(level, brick, room));
                needed +=
                    seen.as_ref().map_or(u64::MAX, |seen| seen.bricks.len() as u64).min(room + 1);
                needed <= room
            });
            if fits {
                let levels = below
                    .iter()
                    .filter_map(|&level| {
                        let known = seen.remove(&level).flatten();
                        known.or_else(|| self.bricks(level, brick, u64::MAX))
                    })
                    .collect();
                let limited = candidates.first() != Some(wanted);
                return Choice { levels, limited, left_out: 0 };
            }
        }

        // Not even the coarsest one fits. The middle of the picture is worth most.
        let Some(mut seen) = numbers.last().and_then(|&l| self.bricks(l, brick, u64::MAX)) else {
            return Choice { limited: !numbers.is_empty(), ..Choice::default() };
        };
        let left_out = (seen.bricks.len() as u64).saturating_sub(room);
        seen.bricks.truncate(usize::try_from(room).unwrap_or(usize::MAX));
        seen.window = BrickBox::around(&seen.bricks);
        Choice { levels: vec![seen], limited: true, left_out }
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
    fn a_box_around_bricks_holds_them_all() {
        assert_eq!(BrickBox::around(&[]), BrickBox::default());
        let bricks = [UVec3::new(3, 1, 7), UVec3::new(1, 4, 7)];
        let expected = BrickBox { min: UVec3::new(1, 1, 7), dims: UVec3::new(3, 4, 1) };
        assert_eq!(BrickBox::around(&bricks), expected);
    }
}
