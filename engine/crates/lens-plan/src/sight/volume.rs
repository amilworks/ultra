//! Volumes.

use lens_core::{
    BrickShape, LevelGeometry, SourceInfo,
    camera::{Extent, RayFrame, VolumeCamera},
    glam::{DVec2, DVec3, UVec3},
    num,
    view::{Detail, VolumeStyle},
};

use super::{BrickBox, NEARLY, is_finest};

/// The most rays per pixel, along each axis.
const MAX_RAYS: u32 = 8;

/// The points `p` with `normal · p + offset ≥ 0`.
#[derive(Clone, Copy, Debug)]
struct HalfSpace {
    normal: DVec3,
    offset: f64,
}

impl HalfSpace {
    /// Bounded by a plane through `at`, on the side of `inside`.
    fn new(normal: DVec3, at: DVec3, inside: DVec3) -> Self {
        let normal = if normal.dot(inside - at) < 0.0 { -normal } else { normal };
        Self { normal, offset: -normal.dot(at) }
    }

    /// Whether some point of a box lies inside, and whether all of them do.
    fn meets(&self, center: DVec3, half: DVec3) -> (bool, bool) {
        let (middle, reach) = (self.normal.dot(center) + self.offset, self.normal.abs().dot(half));
        (middle + reach >= 0.0, middle >= reach)
    }
}

/// Everything that decides which bricks a volume view needs.
#[derive(Debug)]
pub(crate) struct VolumeSight<'a> {
    pub(crate) info: &'a SourceInfo,
    pub(crate) camera: VolumeCamera,
    pub(crate) rays: RayFrame,
    pub(crate) extent: Extent,
    /// The visible box in base coordinates.
    pub(crate) low: DVec3,
    pub(crate) high: DVec3,
    detail: Detail,
    /// What lies in the picture, in base coordinates.
    picture: Vec<HalfSpace>,
}

/// The clip box in base coordinates, rounded to whole slices, at least one per axis.
fn clip_box(size: UVec3, style: &VolumeStyle) -> (DVec3, DVec3) {
    let mut low = DVec3::ZERO;
    let mut high = DVec3::ZERO;
    for (i, [from, to]) in style.clip.into_iter().enumerate() {
        let n = f64::from(size[i]);
        let first = (from * n).round().min(n - 1.0);
        let end = (to * n).round().max(first + 1.0);
        low[i] = first - 0.5;
        high[i] = end - 0.5;
    }
    (low, high)
}

impl<'a> VolumeSight<'a> {
    /// How far from a ray samples are read: one for the gradient, one for the
    /// interpolation there.
    const REACH: f64 = 2.0;

    pub(crate) fn new(
        info: &'a SourceInfo,
        camera: VolumeCamera,
        extent: Extent,
        style: &VolumeStyle,
    ) -> Self {
        let rays = camera.rays(&info.space, extent);
        let (low, high) = clip_box(info.size(), style);

        // The picture is what lies between the planes through its four edges.
        let size = extent.device();
        let ray = |x: f64, y: f64| {
            let (start, direction) = rays.at(size * DVec2::new(x, y));
            (start, start + direction)
        };
        let (eye, middle) = ray(0.5, 0.5);
        let corners = [ray(0.0, 0.0), ray(1.0, 0.0), ray(1.0, 1.0), ray(0.0, 1.0)];
        let mut picture: Vec<_> = corners
            .into_iter()
            .zip(corners.into_iter().cycle().skip(1))
            .map(|((start, end), (_, other))| {
                HalfSpace::new((end - start).cross(other - start), start, middle)
            })
            .collect();
        if camera.perspective().is_some() {
            let normal = rays.direction_du.cross(rays.direction_dv);
            picture.push(HalfSpace::new(normal, eye, middle));
        }
        Self { info, camera, rays, extent, low, high, detail: style.detail, picture }
    }

    /// The first and the last sample of a level in the clip box, per axis.
    pub(crate) fn samples(&self, level: &LevelGeometry) -> (UVec3, UVec3) {
        let (low, high) = (level.from_base(self.low), level.from_base(self.high));
        let (mut first, mut last) = (UVec3::ZERO, UVec3::ZERO);
        for i in 0..3 {
            let end = level.size[i].saturating_sub(1);
            // Those that overlap the box by more than rounding can explain.
            let from = num::nearest_sample(low[i]);
            let to = num::to_i32(num::ceil_u32(high[i] + 0.5 - num::EDGE)) - 1;
            let (from, to) = if from > to {
                let nearest = num::nearest_sample(f64::midpoint(low[i], high[i]));
                (nearest, nearest)
            } else {
                (from, to)
            };
            first[i] = num::to_u32(from).min(end);
            last[i] = num::to_u32(to).min(end);
        }
        (first, last)
    }

    /// The bricks that lie in the clip box and in the picture. `None` if there are more
    /// than `limit`.
    pub(super) fn bricks(
        &self,
        level: &LevelGeometry,
        brick: BrickShape,
        limit: u64,
    ) -> Option<Vec<UVec3>> {
        let (first, last) = self.samples(level);
        let mut found = Vec::new();
        let mut open = vec![BrickBox::holding(first, last, brick)];
        while let Some(part) = open.pop() {
            let (some, all) = self.sees(level, brick, part);
            if !some {
                continue;
            }
            if all || part.count() == 1 {
                if found.len() as u64 + part.count() > limit {
                    return None;
                }
                found.extend(part.bricks());
                continue;
            }
            // The two halves of the longest edge.
            let axis = usize::from(part.dims.y > part.dims.x);
            let axis = if part.dims.z > part.dims[axis] { 2 } else { axis };
            let half = part.dims[axis] / 2;
            let (mut a, mut b) = (part, part);
            a.dims[axis] = half;
            b.min[axis] += half;
            b.dims[axis] -= half;
            open.extend([b, a]);
        }
        Some(found)
    }

    /// Whether some brick of a box may reach into the picture, and whether all of them do. The
    /// first answer may be yes for one just outside, never no for one inside.
    fn sees(&self, level: &LevelGeometry, brick: BrickShape, part: BrickBox) -> (bool, bool) {
        let size = brick.size();
        let low = (part.min * size).as_dvec3() - Self::REACH;
        let high = ((part.min + part.dims) * size).as_dvec3() - 1.0 + Self::REACH;
        let center = level.to_base((low + high) / 2.0);
        let half = (high - low) / 2.0 * level.scale;
        let sides = self.picture.iter().map(|side| side.meets(center, half));
        sides.fold((true, true), |(some, all), side| (some && side.0, all && side.1))
    }

    /// Width of a pixel in world units, in a perspective view at the centre of the view.
    fn pixel(&self) -> f64 {
        self.camera.scale / self.extent.pixel_ratio
    }

    /// The places in the list of levels, the best first: the coarsest level that is as fine
    /// as the pixels, or the finest of all, then coarser ones.
    pub(super) fn candidates(&self, levels: &[LevelGeometry]) -> Vec<usize> {
        let spacing = self.info.space.spacing();
        let sharp = |level: &LevelGeometry| {
            (0..3).all(|axis| {
                self.pixel() / (spacing[axis] * level.scale[axis]) >= NEARLY
                    || levels.first().is_some_and(|finest| is_finest(level, finest, axis))
            })
        };
        let best = match self.detail {
            Detail::Screen => levels.iter().rposition(sharp).unwrap_or(0),
            Detail::Full => 0,
        };
        (best..levels.len()).collect()
    }

    /// Rays per pixel, along each axis, so that no sample of this level falls between them.
    pub(crate) fn rays_per_pixel(&self, level: &LevelGeometry) -> u32 {
        let finest = (self.info.space.spacing() * level.scale).min_element();
        num::ceil_u32(self.pixel() / finest - num::EDGE).clamp(1, MAX_RAYS)
    }

    pub(super) fn distance(&self, base: DVec3) -> f64 {
        let world = self.info.space.index_to_world.transform_point3(base);
        let half = self.extent.device() / 2.0;
        self.camera
            .project(self.extent, world)
            .map_or(f64::MAX, |(pixel, _)| ((pixel - half) / half).length())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        sight::Sight,
        testing::{ROUND, extent, source},
    };
    use lens_core::{Space, camera::Viewpoint, glam::IVec3};
    use proptest::prelude::*;

    const CUBE: BrickShape = BrickShape::CUBE;

    fn front(info: &SourceInfo, size: Extent, scale: f64) -> VolumeCamera {
        let camera = VolumeCamera::fit(&info.space, info.size(), size, Viewpoint::Front, 1.0);
        VolumeCamera { scale, ..camera }
    }

    #[test]
    fn thick_slices_do_not_force_the_finest_level() {
        let flat = [1, 2, 4, 8].map(|f| UVec3::new(f, f, 1));
        let mut info = source(UVec3::new(512, 512, 40), &flat);
        info.space = Space::from_spacing(DVec3::new(1.0, 1.0, 5.0), None);
        let size = extent(200.0, 200.0);
        let camera = front(&info, size, 4.0);
        let level = |detail, room| {
            let style = VolumeStyle { detail, ..VolumeStyle::default() };
            let sight = Sight::Volume(VolumeSight::new(&info, camera, size, &style));
            let choice = sight.choose(CUBE, room, None);
            (choice.levels[0].level, choice.is_limited())
        };
        assert_eq!(level(Detail::Screen, 1000), (2, false));
        assert_eq!(level(Detail::Screen, 1), (3, true));
        assert_eq!(level(Detail::Full, 1000), (0, false));
        assert_eq!(level(Detail::Full, 30), (1, true));
    }

    #[test]
    fn zooming_in_makes_a_volume_sharper() {
        let info = source(UVec3::splat(2048), &ROUND);
        let size = extent(800.0, 800.0);
        let level = |scale| {
            let camera = front(&info, size, scale);
            let sight = VolumeSight::new(&info, camera, size, &VolumeStyle::default());
            Sight::Volume(sight).choose(CUBE, 1000, None).levels[0].level
        };
        assert_eq!([level(2.56), level(1.0), level(0.5), level(0.25)], [2, 2, 1, 0]);
    }

    #[test]
    fn clip_boxes_keep_at_least_one_slice() {
        let style =
            VolumeStyle { clip: [[0.0, 1.0], [0.5, 0.5], [0.99, 1.0]], ..VolumeStyle::default() };
        let (low, high) = clip_box(UVec3::splat(10), &style);
        assert_eq!(low, DVec3::new(-0.5, 4.5, 8.5));
        assert_eq!(high, DVec3::new(9.5, 5.5, 9.5));
    }

    #[test]
    fn samples_beside_the_clip_box_are_left_out() {
        let info = source(UVec3::new(64, 64, 16), &[UVec3::ONE]);
        let style = VolumeStyle {
            clip: [[0.25, 0.5], [0.0, 1.0], [0.25, 0.3125]],
            ..VolumeStyle::default()
        };
        let size = extent(100.0, 100.0);
        let sight = VolumeSight::new(&info, front(&info, size, 1.0), size, &style);
        let at = |factor| {
            let level = LevelGeometry::averaged(info.size(), UVec3::splat(factor));
            let (first, last) = sight.samples(&level);
            (first.to_array(), last.to_array())
        };
        assert_eq!(at(1), ([16, 0, 4], [31, 63, 4]));
        // One slice lies in the lower half of one sample.
        assert_eq!(at(2), ([8, 0, 2], [15, 31, 2]));
        assert_eq!(at(16), ([1, 0, 0], [1, 3, 0]));
    }

    #[test]
    fn a_pixel_gets_a_ray_for_every_sample_it_covers() {
        let info = source(UVec3::splat(64), &ROUND);
        let size = extent(100.0, 100.0);
        let rays = |scale, level: usize| {
            let sight =
                VolumeSight::new(&info, front(&info, size, scale), size, &VolumeStyle::default());
            sight.rays_per_pixel(&info.levels[level].geometry)
        };
        assert_eq!([rays(0.3, 0), rays(1.0, 0), rays(1.1, 0), rays(3.0, 0)], [1, 1, 2, 3]);
        assert_eq!((rays(3.0, 1), rays(99.0, 0)), (2, 8));
    }

    proptest! {
        /// Every brick is in sight that a ray passes through, or that the light on it needs: the
        /// gradient is measured one sample away on each side.
        #[test]
        fn volumes_have_all_the_bricks_they_read(
            turn_x in -300.0_f64..300.0, turn_y in -300.0_f64..300.0, scale in 0.05_f64..2.0,
            fov in prop_oneof![Just(None), Just(Some(30.0)), Just(Some(70.0))],
            px in -0.5_f64..1.5, py in -0.5_f64..1.5, along in 0.0_f64..1.0,
            cut in 0.0_f64..0.9,
        ) {
            let mut info = source(UVec3::new(90, 70, 50), &ROUND);
            info.space = Space::from_spacing(DVec3::new(1.0, 1.0, 2.5), None);
            let size = extent(120.0, 80.0);
            let mut camera = front(&info, size, scale);
            camera.field_of_view = fov;
            camera.orbit(DVec2::new(turn_x, turn_y));
            let style =
                VolumeStyle { clip: [[0.0, 1.0], [cut, 1.0], [0.0, 1.0]], ..VolumeStyle::default() };
            let sight = VolumeSight::new(&info, camera, size, &style);
            // Half of the rays run along an edge of the picture.
            let place = DVec2::new(px, py).clamp(DVec2::ZERO, DVec2::ONE);
            let (o, d) = sight.rays.at(place * size.device());
            // Enter and leave the box.
            let (t0, t1) = ((sight.low - o) / d, (sight.high - o) / d);
            let enter = t0.min(t1).max_element();
            let leave = t0.max(t1).min_element();
            let enter = if fov.is_some() { enter.max(0.0) } else { enter };
            prop_assume!(enter < leave);
            let base = o + d * (enter + (leave - enter) * along);
            let level = info.levels[1].geometry;
            let shape = BrickShape::from_log2(3, 3, 3).unwrap();
            let q = level.from_base(base);
            let bricks = sight.bricks(&level, shape, u64::MAX).unwrap();
            let (first, last) = sight.samples(&level);
            let sides = [IVec3::ZERO, IVec3::X, IVec3::Y, IVec3::Z];
            for (side, corner) in sides.into_iter().flat_map(|side| (0..8).map(move |i| (side, i))) {
                let step = IVec3::new(corner & 1, corner >> 1 & 1, corner >> 2);
                for sample in [step + side, step - side] {
                    let sample = num::floor_ivec3(q) + sample;
                    let sample = num::to_uvec3(sample).clamp(first, last);
                    let brick = sample >> shape.log2();
                    prop_assert!(bricks.contains(&brick), "{sample} {brick} {bricks:?}");
                }
            }
        }

        /// Dividing finds the same bricks as looking at each of them.
        #[test]
        fn dividing_misses_nothing_and_repeats_nothing(
            turn_x in -300.0_f64..300.0, turn_y in -300.0_f64..300.0, scale in 0.02_f64..1.0,
        ) {
            let info = source(UVec3::new(300, 200, 260), &[UVec3::ONE]);
            let size = extent(120.0, 80.0);
            let mut camera = front(&info, size, scale);
            camera.orbit(DVec2::new(turn_x, turn_y));
            let sight = VolumeSight::new(&info, camera, size, &VolumeStyle::default());
            let level = info.levels[0].geometry;
            let shape = BrickShape::from_log2(5, 5, 5).unwrap();
            let mut found = sight.bricks(&level, shape, u64::MAX).unwrap();
            let all = BrickBox { min: UVec3::ZERO, dims: shape.grid(level.size) };
            let mut expected: Vec<_> = all
                .bricks()
                .filter(|&min| sight.sees(&level, shape, BrickBox { min, dims: UVec3::ONE }).0)
                .collect();
            found.sort_by_key(UVec3::to_array);
            expected.sort_by_key(UVec3::to_array);
            prop_assert_eq!(&found, &expected);
            if let Some(fewer) = expected.len().checked_sub(1) {
                prop_assert!(sight.bricks(&level, shape, fewer as u64).is_none());
            }
        }
    }
}
