//! The samples of a level: "Missing samples" in `docs/picture.md`. The rule for averages with
//! missing samples is [`Average`](lens_core::average::Average).

use lens_core::{
    Axis, LevelGeometry, SourceInfo,
    glam::{DVec3, IVec3},
    num,
    voxel::MISSING_THRESHOLD_F32,
};

use crate::{Samples, interval::Interval};

/// The samples of one level at one time point.
pub(crate) struct Grid<'a, S> {
    samples: &'a S,
    level: u32,
    time: u32,
    /// The code that means "no data", as a sample has it.
    no_data: Option<f64>,
    pub(crate) geometry: LevelGeometry,
}

impl<'a, S: Samples> Grid<'a, S> {
    /// `None` if the source has no such level.
    pub(crate) fn new(info: &SourceInfo, samples: &'a S, level: u32, time: u32) -> Option<Self> {
        let geometry = info.levels.get(level as usize)?.geometry;
        let no_data = info.no_data.map(|code| info.voxel.no_data(code));
        Some(Self { samples, level, time, no_data, geometry })
    }

    /// The code of a sample of the level, `None` if it is missing.
    pub(crate) fn code(&self, channel: u32, index: IVec3) -> Option<f64> {
        let code = self.samples.code(self.level, self.time, channel, num::to_uvec3(index))?;
        // What is not a number is not below the limit either.
        let is_value = code.abs() < f64::from(MISSING_THRESHOLD_F32);
        (is_value && Some(code) != self.no_data).then_some(code)
    }

    /// The last sample along an axis. The first one is 0.
    pub(crate) fn last(&self, axis: Axis) -> i32 {
        num::to_i32(self.geometry.size[axis.index()]) - 1
    }

    /// A position in base coordinates in the coordinates of the level.
    pub(crate) fn local(&self, axis: Axis, base: f64) -> f64 {
        self.geometry.from_base(DVec3::splat(base))[axis.index()]
    }

    /// The sample that is nearest to a position in base coordinates.
    pub(crate) fn nearest(&self, axis: Axis, base: f64) -> i32 {
        num::nearest_sample(self.local(axis, base)).min(self.last(axis)).max(0)
    }

    /// The samples whose interval overlaps an interval of base coordinates by more than `ε`,
    /// and by how much of a sample.
    pub(crate) fn overlapping(&self, axis: Axis, base: Interval) -> Vec<(i32, f64)> {
        let wanted = base.map(|edge| self.local(axis, edge));
        (0..=self.last(axis))
            .map(|sample| (sample, Interval::of_sample(sample).overlap(wanted)))
            .filter(|&(_, overlap)| overlap > num::EDGE)
            .collect()
    }
}
