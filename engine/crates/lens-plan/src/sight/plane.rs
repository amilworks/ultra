//! Slices and slabs.

use lens_core::{
    BrickShape, Layout, Level, LevelGeometry, SourceInfo,
    camera::{Extent, PlaneFrame},
    glam::{DVec2, DVec3},
    num,
    view::Slab,
};

use super::{BrickBox, InSight, NEARLY, Purpose, is_finest, stages};

/// The most samples per pixel, along one axis, that are read to keep every slice of a
/// pyramid that also shrinks along the normal.
const DETOUR: f64 = 4.0;

/// The samples along the normal that make up a slice or slab in one level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Slices {
    pub(crate) first: u32,
    /// At least one.
    pub(crate) count: u32,
    /// Overlap of the first and the last sample with the slab, in samples.
    pub(crate) ends: DVec2,
}

/// Everything that decides which bricks a slice needs.
#[derive(Debug)]
pub(crate) struct PlaneSight<'a> {
    pub(crate) info: &'a SourceInfo,
    pub(crate) layout: Layout,
    pub(crate) frame: PlaneFrame,
    pub(crate) extent: Extent,
    /// The slice, in level-0 samples.
    pub(crate) slice: i32,
    pub(crate) slab: Slab,
    /// Whether samples are compared with a threshold before they are averaged.
    pub(crate) compares: bool,
}

impl PlaneSight<'_> {
    /// The same view of another slice.
    pub(crate) fn at(&self, slice: i32) -> Self {
        let mut frame = self.frame;
        frame.origin[self.layout.normal.index()] = f64::from(slice);
        Self { frame, slice, ..*self }
    }

    /// Samples of a level per device pixel, to the right and down.
    pub(crate) fn footprint(&self, level: &LevelGeometry) -> DVec2 {
        self.layout.pick((self.frame.du + self.frame.dv).abs() / level.scale)
    }

    /// Whether no more samples of a level lie in a pixel than may be read for one.
    fn is_near(&self, level: &LevelGeometry) -> bool {
        (self.footprint(level) * NEARLY).cmple(DVec2::splat(DETOUR)).all()
    }

    /// Samples in the chunks that a viewport of this size needs of a level, cut into such bricks,
    /// on average over all places. With those that are in sight, the level would change while
    /// somebody drags a slice.
    fn usual_cost(&self, level: &Level, brick: BrickShape) -> f64 {
        let (PlaneFrame { du, dv, .. }, pixels) = (self.frame, self.extent.device());
        let slab = self.layout.normal.unit() * self.slab.slices.as_dvec3();
        let seen = ((du * pixels.x + dv * pixels.y).abs() + slab) / level.geometry.scale;
        // The chunks at its edges count as a whole.
        let chunk = level.cut_across(brick.normal()).chunk_size();
        let touched = seen.max(DVec3::ONE) - 1.0 + chunk.as_dvec3();
        touched.min(level.geometry.size.as_dvec3()).element_product()
    }

    /// Whether level 0 is less to load than this one, which the server would have to compute. It
    /// does so in boxes that hold many slices each.
    pub(super) fn prefers_base(&self, level: u32, brick: BrickShape) -> bool {
        let levels = &self.info.levels;
        levels.first().zip(levels.get(level as usize)).is_some_and(|(base, other)| {
            other.computed
                && self.is_near(&base.geometry)
                && self.usual_cost(base, brick) < self.usual_cost(other, brick)
        })
    }

    /// Whether the level in between does not pay, because it is more than half as much to load as
    /// the wanted one. That happens if the server would have to compute it, or if only the wanted
    /// one has chunks for such slices.
    pub(super) fn is_straight(&self, levels: &[InSight], brick: BrickShape) -> bool {
        let find = |wanted| {
            let at = stages(levels.len()).find(|(purpose, _)| *purpose == wanted)?.1;
            self.info.levels.get(levels.get(at)?.level as usize)
        };
        find(Purpose::Preview).zip(find(Purpose::Wanted)).is_some_and(|(preview, wanted)| {
            let is_flat = wanted.cut_across(brick.normal()) != *wanted;
            (preview.computed || is_flat)
                && 2.0 * self.usual_cost(preview, brick) > self.usual_cost(wanted, brick)
        })
    }

    /// The level-0 slices of the slab, first and end.
    fn slab(&self) -> (i32, i32) {
        let axis = self.layout.normal.index();
        let size = num::to_i32(self.info.size()[axis]);
        let slices = num::to_i32(self.slab.slices[axis]);
        let first = self.slice.saturating_sub((slices - 1) / 2);
        (first.max(0), first.saturating_add(slices).min(size))
    }

    /// The samples of a level to show. `None` if it does not have all of them, as in a pyramid
    /// whose coarser levels are cropped: a part of a slab would be another slab.
    pub(crate) fn slices(&self, level: &LevelGeometry) -> Option<Slices> {
        let normal = self.layout.normal;
        if self.slab.slices[normal.index()] <= 1 {
            let first = level.sample_at(normal, f64::from(self.slice))?;
            return Some(Slices { first, count: 1, ends: DVec2::ONE });
        }
        let axis = normal.index();
        let size = f64::from(level.size[axis]);
        // In samples, measured from the lower edge of sample 0.
        let at = |base: f64| (base - level.offset[axis]) / level.scale[axis] + 0.5;
        let (first, end) = self.slab();
        let has = |slice: i32| (-num::EDGE..=size + num::EDGE).contains(&at(f64::from(slice)));
        if !has(first) || !has(end - 1) {
            return None;
        }
        let edge = |slice: i32| at(f64::from(slice) - 0.5).clamp(0.0, size);
        let (low, high) = (edge(first), edge(end));
        // A sample that is only touched does not belong to the slab.
        let first = num::to_u32(num::floor_i32(low + num::EDGE));
        let end = num::ceil_u32(high - num::EDGE);
        let count = end.checked_sub(first).filter(|count| *count > 0)?;
        let ends =
            DVec2::new(f64::from(first + 1).min(high) - low, high - f64::from(end - 1).max(low));
        Some(Slices { first, count, ends: ends.min(DVec2::ONE) })
    }

    /// The level-0 slices that the samples on screen stand for, first and count: those
    /// whose centres they cover.
    pub(crate) fn base_slices(&self, level: &LevelGeometry) -> Option<[u32; 2]> {
        let slices = self.slices(level)?;
        let axis = self.layout.normal.index();
        // The first slice whose centre is not below the lower edge of a sample.
        let base = |sample: u32| {
            let edge = f64::from(sample) - 0.5 - num::EDGE;
            num::ceil_u32(edge * level.scale[axis] + level.offset[axis])
        };
        let first = base(slices.first);
        let end = base(slices.first + slices.count);
        let end = end.min(self.info.size()[axis]).max(first + 1);
        Some([first, end - first])
    }

    /// The bricks under the viewport.
    pub(super) fn bricks(&self, level: &LevelGeometry, brick: BrickShape) -> BrickBox {
        let Some(slices) = self.slices(level) else { return BrickBox::default() };
        let corner = level.from_base(self.frame.at(DVec2::ZERO));
        let opposite = level.from_base(self.frame.at(self.extent.device()));
        let mut low = corner.min(opposite);
        let mut high = corner.max(opposite);
        for (run, width) in self.layout.axes().into_iter().zip(self.footprint(level).to_array()) {
            // Half the filter to each side.
            low[run.axis.index()] -= width.max(1.0) / 2.0;
            high[run.axis.index()] += width.max(1.0) / 2.0;
        }
        let normal = self.layout.normal.index();
        low[normal] = f64::from(slices.first);
        high[normal] = f64::from(slices.first + slices.count - 1);
        let last = level.size.as_dvec3() - 0.5;
        if high.cmplt(DVec3::splat(-0.5)).any() || low.cmpgt(last).any() {
            return BrickBox::default();
        }
        let sample = |position| {
            num::to_uvec3(num::nearest_samples(position))
                .min(level.size.saturating_sub(lens_core::glam::UVec3::ONE))
        };
        BrickBox::holding(sample(low), sample(high), brick)
    }

    /// The places in the list of levels, the best first: the coarsest level that is not
    /// blurred and has every slice, then the coarsest that is not blurred, then coarser ones.
    ///
    /// The samples of coarser levels are averages, and those say little about which samples are above
    /// a threshold. For that it is the finest level that a pixel can afford, and then coarser ones.
    pub(super) fn candidates(&self, levels: &[LevelGeometry]) -> Vec<usize> {
        let axes = self.layout.axes().map(|run| run.axis.index());
        let normal = self.layout.normal.index();
        let sharp = |level: &LevelGeometry| {
            axes.into_iter().zip(self.footprint(level).to_array()).all(|(axis, width)| {
                width >= NEARLY
                    || levels.first().is_some_and(|finest| is_finest(level, finest, axis))
            })
        };
        let keeps_slices =
            |level: &LevelGeometry| level.scale[normal] * NEARLY <= 1.0 && self.is_near(level);
        let is_good = |level: &LevelGeometry| sharp(level) && keeps_slices(level);
        let coarsest = levels.iter().rposition(sharp).unwrap_or(0);
        if self.compares {
            return (levels.iter().position(is_good).unwrap_or(coarsest)..levels.len()).collect();
        }
        let best = levels.iter().rposition(is_good);
        best.filter(|best| *best != coarsest).into_iter().chain(coarsest..levels.len()).collect()
    }

    pub(super) fn distance(&self, base: DVec3) -> f64 {
        let half = self.extent.device() / 2.0;
        ((self.frame.project(base) - half) / half).length()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::{
        sight::Sight,
        testing::{ROUND, computed, extent, source},
    };
    use lens_core::{
        Axis,
        camera::PlaneCamera,
        geometry::ScreenAxis,
        glam::{IVec3, UVec3},
        source::ChunkShape,
        view::Projection,
    };
    use proptest::prelude::*;

    const PLANAR: BrickShape = BrickShape::planar(Axis::Z);
    const FLAT: [UVec3; 4] =
        [UVec3::ONE, UVec3::new(2, 2, 1), UVec3::new(4, 4, 1), UVec3::new(8, 8, 1)];

    fn plane(info: &SourceInfo, scale: f64, size: Extent, slab: Slab) -> PlaneSight<'_> {
        let layout = Layout::stored(Axis::Z);
        let center = info.size().as_dvec3() / 2.0 - 0.5;
        let camera = PlaneCamera { normal: Axis::Z, center, scale };
        let frame = camera.frame(&info.space, size, 4.0, layout);
        PlaneSight { info, layout, frame, extent: size, slice: 4, slab, compares: false }
    }

    #[test]
    fn a_slice_uses_the_coarsest_level_that_is_not_blurred() {
        let info = source(UVec3::new(4096, 4096, 50), &FLAT);
        let level = |scale| {
            let sight = Sight::Plane(plane(&info, scale, extent(500.0, 500.0), Slab::default()));
            let choice = sight.choose(PLANAR, 400, None);
            assert!(!choice.is_limited());
            choice.levels[0].level
        };
        assert_eq!(
            [level(0.25), level(1.0), level(1.9), level(2.0), level(5.0), level(100.0)],
            [0, 0, 0, 1, 2, 3]
        );
    }

    #[test]
    fn a_threshold_uses_the_finest_level_that_is_affordable() {
        let info = source(UVec3::new(4096, 4096, 50), &FLAT);
        let level = |scale, room| {
            let plane = plane(&info, scale, extent(500.0, 500.0), Slab::default());
            let choice =
                Sight::Plane(PlaneSight { compares: true, ..plane }).choose(PLANAR, room, None);
            choice.levels[0].level
        };
        let levels = [0.25, 1.0, 2.0, 4.0, 5.0, 9.0, 100.0].map(|scale| level(scale, 400));
        assert_eq!(levels, [0, 0, 0, 0, 1, 2, 3]);
        assert_eq!(level(4.0, 30), 1, "level 0 needs 64 bricks");
    }

    #[test]
    fn slices_are_kept_while_that_is_affordable() {
        let info = source(UVec3::new(4096, 4096, 512), &ROUND);
        let level = |scale, room| {
            let sight = Sight::Plane(plane(&info, scale, extent(500.0, 500.0), Slab::default()));
            let choice = sight.choose(PLANAR, room, None);
            (choice.levels[0].level, choice.is_limited())
        };
        assert_eq!(level(4.0, 400), (0, false), "level 0 keeps every slice");
        assert_eq!(level(4.0, 20), (2, true), "too many bricks");
        assert_eq!(level(8.0, 400), (3, false), "too many samples per pixel");
    }

    /// The server computes the others in boxes that hold many slices each.
    #[test]
    fn a_slice_of_level_0_is_shown_if_it_is_less_to_load() {
        let mut info = computed(UVec3::new(2048, 2048, 160), &FLAT);
        let level = |info: &SourceInfo, scale, room| {
            let sight = Sight::Plane(plane(info, scale, extent(500.0, 500.0), Slab::default()));
            let choice = sight.choose(PLANAR, room, None);
            (choice.levels[0].level, choice.is_limited())
        };
        assert_eq!([2.0, 4.0].map(|scale| level(&info, scale, 400)), [(0, false); 2]);
        let sight = Sight::Plane(plane(&info, 4.0, extent(500.0, 500.0), Slab::default()));
        let [any, best] = [None, Some(0)].map(|coarser| sight.choose(PLANAR, 400, coarser));
        assert_eq!((any.is_lighter, best.is_lighter, best.levels[0].level), (true, false, 2));
        assert_eq!(level(&info, 4.0, 20), (2, false), "too many bricks");
        assert_eq!(level(&info, 5.0, 400), (2, false), "too many samples per pixel");
        for level in &mut info.levels {
            level.chunk.z = 1;
        }
        assert_eq!(level(&info, 4.0, 400), (2, false), "that is less to load");

        let mut stored = computed(UVec3::new(2048, 2048, 160), &FLAT);
        for level in &mut stored.levels {
            level.computed = false;
        }
        assert_eq!([2.0, 4.0].map(|scale| level(&stored, scale, 400)), [(1, false), (2, false)]);
    }

    /// With four samples of level 0 in a pixel, a viewport of 500 pixels touches tiles with 2255 of
    /// them along an axis on average, and boxes with 627 samples of level 2.
    #[test]
    fn whole_chunks_are_loaded_of_every_level() {
        let level = |edge, slices, boxes| {
            let mut info = computed(UVec3::new(edge, edge, 160), &FLAT);
            for level in &mut info.levels[1..] {
                level.chunk.z = boxes;
            }
            let slab = Slab { slices: UVec3::new(1, 1, slices), ..Slab::default() };
            let sight = Sight::Plane(plane(&info, 4.0, extent(500.0, 500.0), slab));
            sight.choose(PLANAR, 400, None).levels[0].level
        };
        assert_eq!([12, 13].map(|boxes| level(4096, 1, boxes)), [2, 0], "slices in a box");
        assert_eq!([15, 17].map(|boxes| level(1024, 1, boxes)), [2, 0], "a picture as a whole");
        assert_eq!(level(4096, 4, 32), 2, "a slab needs more tiles, and the same boxes");
    }

    /// With five images, one of them is about as much to load as the boxes of the next level.
    #[test]
    fn a_slice_that_is_dragged_keeps_its_level() {
        let mut info = computed(UVec3::new(4096, 4096, 5), &FLAT);
        info.levels[0].chunk = ChunkShape { x: 1024, y: 1024, z: 1, c: 1, t: 1 };
        for scale in [2.0, 2.5, 3.0, 3.5, 4.0] {
            let level = |step| {
                let mut sight = plane(&info, scale, extent(700.0, 450.0), Slab::default());
                sight.frame.origin += DVec3::new(64.0, 48.0, 0.0) * f64::from(step);
                Sight::Plane(sight).choose(PLANAR, 400, None).levels[0].level
            };
            let levels: BTreeSet<u32> = (-15..15).map(level).collect();
            assert_eq!(levels.len(), 1, "{levels:?} with {scale} samples in a pixel");
        }
    }

    /// Nobody waits for something better that takes as long as the best. There is a little less
    /// than half as much to load of level 2 as there is of level 0, or a little more.
    #[test]
    fn a_level_in_between_that_does_not_pay_is_left_out() {
        let loaded = |boxes, is_computed| {
            let mut info = computed(UVec3::new(2048, 2048, 160), &ROUND);
            for level in &mut info.levels[1..] {
                (level.chunk.z, level.computed) = (boxes, is_computed);
            }
            let sight = Sight::Plane(plane(&info, 1.0, extent(900.0, 900.0), Slab::default()));
            let choice = sight.choose(PLANAR, 400, None);
            choice.loaded().map(|(_, seen)| seen.level).collect::<Vec<_>>()
        };
        assert_eq!(loaded(5, true), [3, 2, 0]);
        assert_eq!(loaded(6, true), [3, 0]);
        assert_eq!(loaded(6, false), [3, 2, 0], "the server has it at hand");
    }

    #[test]
    fn what_does_not_fit_at_all_is_cut_from_the_outside() {
        let info = source(UVec3::new(2560, 2560, 8), &[UVec3::ONE]);
        let sight = Sight::Plane(plane(&info, 10.0, extent(256.0, 256.0), Slab::default()));
        let choice = sight.choose(PLANAR, 4, None);
        assert!(choice.is_limited());
        assert_eq!((choice.levels[0].bricks.len(), choice.left_out), (4, 96));
        let middle = BrickBox { min: UVec3::new(4, 4, 4), dims: UVec3::new(2, 2, 1) };
        assert_eq!(choice.levels[0].window, middle);
    }

    #[test]
    fn a_level_without_the_slice_is_not_used() {
        let mut info = source(UVec3::new(4096, 4096, 50), &FLAT);
        // The coarsest level was cropped to the first three slices.
        info.levels[3].geometry.size.z = 3;
        let sight = Sight::Plane(plane(&info, 100.0, extent(500.0, 500.0), Slab::default()));
        let levels: Vec<_> =
            sight.choose(PLANAR, 400, None).levels.iter().map(|l| l.level).collect();
        assert_eq!(levels, [2]);
    }

    #[test]
    fn one_slice_is_the_sample_over_its_centre() {
        let info = source(UVec3::new(1, 1, 10), &[UVec3::ONE]);
        let mut sight = plane(&info, 1.0, extent(10.0, 10.0), Slab::default());
        let strided = LevelGeometry {
            size: UVec3::new(1, 1, 5),
            scale: DVec3::new(1.0, 1.0, 2.0),
            offset: DVec3::ZERO,
        };
        assert_eq!(sight.slices(&strided).unwrap().first, 2);
        sight.slice = 5;
        // Slice 5 lies on the edge between samples 2 and 3, and belongs to the upper one.
        assert_eq!(sight.slices(&strided).unwrap().first, 3);
        assert_eq!(sight.base_slices(&strided), Some([5, 2]));
    }

    #[test]
    fn a_slab_takes_every_sample_it_overlaps() {
        let info = source(UVec3::new(1, 1, 10), &[UVec3::ONE]);
        let slab = Slab { slices: UVec3::new(1, 2, 5), projection: Projection::Mean };
        let mut sight = plane(&info, 1.0, extent(10.0, 10.0), slab);
        let base = LevelGeometry::base(UVec3::new(1, 1, 10));
        let whole = Slices { first: 2, count: 5, ends: DVec2::ONE };
        assert_eq!(sight.slices(&base), Some(whole));
        // Slices 2 to 6 are samples 1, 2 and half of 3.
        let halved = LevelGeometry::averaged(UVec3::new(1, 1, 10), UVec3::new(1, 1, 2));
        let part = Slices { first: 1, count: 3, ends: DVec2::new(1.0, 0.5) };
        assert_eq!(sight.slices(&halved), Some(part));
        // Five slices inside one sample.
        let coarse = LevelGeometry::averaged(UVec3::new(1, 1, 10), UVec3::new(1, 1, 10));
        let inside = sight.slices(&coarse).unwrap();
        assert_eq!((inside.first, inside.count), (0, 1));
        assert!(inside.ends.abs_diff_eq(DVec2::splat(0.5), 1e-9));
        assert_eq!(sight.base_slices(&coarse), Some([0, 10]));
        // At the end of the stack the slab is shorter.
        sight.slice = 9;
        assert_eq!(sight.slices(&base).map(|s| (s.first, s.count)), Some((7, 3)));
        assert_eq!(sight.base_slices(&base), Some([7, 3]));
    }

    #[test]
    fn a_level_with_a_part_of_the_slab_is_not_used() {
        let info = source(UVec3::new(1, 1, 11), &[UVec3::ONE]);
        let slab = Slab { slices: UVec3::new(1, 1, 5), projection: Projection::Maximum };
        let mut sight = plane(&info, 1.0, extent(10.0, 10.0), slab);
        // Many writers drop the last slice of an odd number.
        let mut halved = LevelGeometry::averaged(UVec3::new(1, 1, 10), UVec3::new(1, 1, 2));
        let slices = |sight: &PlaneSight<'_>, level: &LevelGeometry| {
            sight.slices(level).map(|slices| (slices.first, slices.count))
        };
        sight.slice = 7;
        assert_eq!(slices(&sight, &halved), Some((2, 3)), "slices 5 to 9");
        sight.slice = 8;
        assert_eq!(slices(&sight, &halved), None, "slice 10 is missing");
        // A level may also begin later.
        halved.offset.z += 2.0;
        sight.slice = 2;
        assert_eq!(slices(&sight, &halved), None, "slices 0 and 1 are missing");
        sight.slice = 4;
        assert_eq!(slices(&sight, &halved), Some((0, 3)), "slices 2 to 6");
        // The finest one always has what there is.
        for slice in 0..11 {
            sight.slice = slice;
            assert!(sight.slices(&LevelGeometry::base(info.size())).is_some());
        }
    }

    proptest! {
        /// Every sample that the filter of any pixel can touch is in a listed brick.
        #[test]
        fn slices_have_all_the_bricks_they_read(
            cx in 0.0_f64..300.0, cy in 0.0_f64..200.0, index in 0_usize..4,
            scale in prop_oneof![0.05_f64..12.0, Just(1.0), Just(2.0), Just(0.5)],
            px in 0_u32..173, py in 0_u32..91, right: bool, down: bool, turned: bool,
        ) {
            let info = source(UVec3::new(300, 200, 20), &FLAT);
            let size = extent(173.0, 91.0);
            let (a, b) = if turned { (Axis::Y, Axis::X) } else { (Axis::X, Axis::Y) };
            let layout = Layout {
                normal: Axis::Z,
                right: ScreenAxis { axis: a, mirrored: right },
                down: ScreenAxis { axis: b, mirrored: down },
            };
            let camera = PlaneCamera { normal: Axis::Z, center: DVec3::new(cx, cy, 0.0), scale };
            let sight = PlaneSight {
                info: &info,
                layout,
                frame: camera.frame(&info.space, size, 7.0, layout),
                extent: size,
                slice: 7,
                slab: Slab::default(),
                compares: false,
            };
            let level = info.levels[index].geometry;
            let shape = BrickShape::from_log2(4, 4, 0).unwrap();
            let bricks = sight.bricks(&level, shape);
            let pixel = DVec2::new(f64::from(px) + 0.5, f64::from(py) + 0.5);
            let q = level.from_base(sight.frame.at(pixel));
            let reach = sight.footprint(&level).max(DVec2::ONE) / 2.0;
            for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let mut corner = q;
                corner[a.index()] += x * reach.x;
                corner[b.index()] += y * reach.y;
                let sample = num::nearest_samples(corner);
                if sample.cmplt(IVec3::ZERO).any() || sample.cmpge(num::to_ivec3(level.size)).any() {
                    continue;
                }
                let brick = num::to_uvec3(sample) >> shape.log2();
                let end = bricks.min + bricks.dims;
                prop_assert!(
                    brick.cmpge(bricks.min).all() && brick.cmplt(end).all(),
                    "{} {} {:?}", sample, brick, bricks
                );
            }
        }
    }
}
