//! Where samples lie: in a level, in the full-resolution grid, and in the world.

use glam::{DAffine3, DMat3, DVec2, DVec3, UVec3};
use serde::{Deserialize, Serialize};

use crate::num;

/// One of the three storage axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Axis {
    /// The fastest axis in memory.
    X,
    /// The second axis.
    Y,
    /// The slowest spatial axis.
    Z,
}

impl Axis {
    /// All axes in order.
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    /// 0 for x, 1 for y, 2 for z.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    /// The other two axes, in storage order.
    #[must_use]
    pub const fn others(self) -> [Self; 2] {
        match self {
            Self::Z => [Self::X, Self::Y],
            Self::Y => [Self::X, Self::Z],
            Self::X => [Self::Y, Self::Z],
        }
    }

    /// The unit vector along this axis.
    #[must_use]
    pub const fn unit(self) -> DVec3 {
        match self {
            Self::X => DVec3::X,
            Self::Y => DVec3::Y,
            Self::Z => DVec3::Z,
        }
    }
}

/// The grid of one resolution level and its place in the full-resolution grid.
///
/// `base = scale * index + offset`, where `base` is an index coordinate of level 0.
/// A level made by averaging blocks of `f` samples has `scale = f` and
/// `offset = (f - 1) / 2`. A level made by taking every `f`-th sample has the same
/// scale and `offset = 0`. The difference reaches 15.5 pixels at level 5, so it
/// must come from the file and is never guessed here.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelGeometry {
    /// Samples per axis.
    pub size: UVec3,
    /// Level-0 samples per sample of this level.
    pub scale: DVec3,
    /// The level-0 index coordinate of this level's first sample.
    pub offset: DVec3,
}

impl LevelGeometry {
    /// Level 0 of a grid of this size.
    #[must_use]
    pub const fn base(size: UVec3) -> Self {
        Self { size, scale: DVec3::ONE, offset: DVec3::ZERO }
    }

    /// A level made by averaging blocks of `factor` samples. The last block of an
    /// axis may be partial.
    #[must_use]
    pub fn averaged(base_size: UVec3, factor: UVec3) -> Self {
        let scale = factor.max(UVec3::ONE).as_dvec3();
        let size = (base_size.as_dvec3() / scale).ceil();
        Self {
            size: UVec3::new(num::ceil_u32(size.x), num::ceil_u32(size.y), num::ceil_u32(size.z)),
            scale,
            offset: (scale - 1.0) / 2.0,
        }
    }

    /// The level-0 position of an index coordinate of this level.
    #[must_use]
    pub fn to_base(&self, index: DVec3) -> DVec3 {
        self.scale * index + self.offset
    }

    /// The index coordinate in this level of a level-0 position.
    #[must_use]
    pub fn from_base(&self, base: DVec3) -> DVec3 {
        (base - self.offset) / self.scale
    }

    /// The sample of this level that covers a level-0 position along one axis.
    /// `None` when the level has no sample there, as in a cropped pyramid. A position on
    /// the outer edge of the last sample still belongs to it.
    #[must_use]
    pub fn sample_at(&self, axis: Axis, base: f64) -> Option<u32> {
        let i = axis.index();
        let local = (base - self.offset[i]) / self.scale[i];
        let size = self.size[i];
        let covered = -0.5 - num::EDGE..=f64::from(size) - 0.5 + num::EDGE;
        if size == 0 || !covered.contains(&local) {
            return None;
        }
        Some(num::to_u32(num::nearest_sample(local)).min(size - 1))
    }
}

/// Which way world coordinates point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpaceFrame {
    /// x runs right, y runs down, z runs away from the viewer.
    #[default]
    Image,
    /// Anatomical, RAS+: x to the patient's right, y anterior, z superior.
    Patient,
}

/// A direction in the patient.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Direction {
    /// Patient's right.
    R,
    /// Patient's left.
    L,
    /// Front.
    A,
    /// Back.
    P,
    /// Towards the head.
    S,
    /// Towards the feet.
    I,
}

impl Direction {
    /// The other end of the same line.
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::R => Self::L,
            Self::L => Self::R,
            Self::A => Self::P,
            Self::P => Self::A,
            Self::S => Self::I,
            Self::I => Self::S,
        }
    }
}

/// The name of a slice through a patient.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Anatomy {
    /// Across the line from feet to head.
    Axial,
    /// Across the line from back to front.
    Coronal,
    /// Across the line from left to right.
    Sagittal,
}

/// How slices of patient data are turned on the screen.
///
/// The head is at the top, and in axial slices the front. Data that is not in a patient
/// always appears as it is stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Convention {
    /// The patient's left is on the left, and in sagittal slices the front is on the
    /// right. Tools for brain research show it like this.
    #[default]
    Neurological,
    /// The patient's right is on the left, and in sagittal slices the front is on the
    /// left. Hospital viewers show it like this.
    Radiological,
    /// Rows and columns as they are stored, whatever that means for the patient.
    AsStored,
}

/// A storage axis on the screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScreenAxis {
    /// The axis.
    pub axis: Axis,
    /// Whether its indices fall in the direction of the screen axis.
    pub mirrored: bool,
}

/// How a slice lies on the screen: which storage axis runs to the right and which down.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Layout {
    /// The axis across the slice.
    pub normal: Axis,
    /// What runs from left to right.
    pub right: ScreenAxis,
    /// What runs from top to bottom.
    pub down: ScreenAxis,
}

impl Layout {
    /// Rows and columns as they are stored.
    ///
    /// ```
    /// use lens_core::{Axis, Layout};
    /// let layout = Layout::stored(Axis::Y);
    /// assert_eq!((layout.right.axis, layout.down.axis), (Axis::X, Axis::Z));
    /// ```
    #[must_use]
    pub const fn stored(normal: Axis) -> Self {
        let [right, down] = normal.others();
        Self {
            normal,
            right: ScreenAxis { axis: right, mirrored: false },
            down: ScreenAxis { axis: down, mirrored: false },
        }
    }

    /// The axes that run to the right and down.
    #[must_use]
    pub const fn axes(self) -> [ScreenAxis; 2] {
        [self.right, self.down]
    }

    /// The components of `v` along the axes that run to the right and down.
    #[must_use]
    pub fn pick(self, v: DVec3) -> DVec2 {
        DVec2::new(v[self.right.axis.index()], v[self.down.axis.index()])
    }
}

/// The physical space of a source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Space {
    /// Level-0 index coordinates to world coordinates.
    pub index_to_world: DAffine3,
    /// The unit of world coordinates, as the file names it. `None` when the file
    /// gives no unit; lengths are then shown without one.
    pub unit: Option<String>,
    /// Which way the world axes point.
    #[serde(default)]
    pub frame: SpaceFrame,
}

impl Default for Space {
    fn default() -> Self {
        Self::from_spacing(DVec3::ONE, None)
    }
}

impl Space {
    /// Space with axis-aligned samples `spacing` apart. A spacing that is not a
    /// positive number becomes 1 on that axis only.
    #[must_use]
    pub fn from_spacing(spacing: DVec3, unit: Option<String>) -> Self {
        let usable = |s: f64| if s.is_finite() && s > 0.0 { s } else { 1.0 };
        let spacing = DVec3::new(usable(spacing.x), usable(spacing.y), usable(spacing.z));
        Self { index_to_world: DAffine3::from_scale(spacing), unit, frame: SpaceFrame::Image }
    }

    /// Whether the transform can be inverted, which every view needs.
    #[must_use]
    pub fn is_usable(&self) -> bool {
        let determinant = self.index_to_world.matrix3.determinant();
        self.index_to_world.is_finite() && determinant.is_finite() && determinant != 0.0
    }

    /// Distance between neighbouring samples along each storage axis.
    ///
    /// Read from the transform, not from a separate spacing field, so that a
    /// ruler and a cursor position can never disagree.
    #[must_use]
    pub fn spacing(&self) -> DVec3 {
        let m = self.index_to_world.matrix3;
        DVec3::new(m.x_axis.length(), m.y_axis.length(), m.z_axis.length())
    }

    /// The smallest sample distance. Opacity in 3D refers to this length.
    #[must_use]
    pub fn finest_spacing(&self) -> f64 {
        self.spacing().min_element()
    }

    /// World coordinates to level-0 index coordinates.
    #[must_use]
    pub fn world_to_index(&self) -> DAffine3 {
        self.index_to_world.inverse()
    }

    /// The patient direction in which each storage axis increases, or `None` for
    /// data that is not in a patient. Oblique axes get the nearest direction.
    #[must_use]
    pub fn directions(&self) -> Option<[Direction; 3]> {
        if self.frame != SpaceFrame::Patient {
            return None;
        }
        let ends = [
            (Direction::R, Direction::L),
            (Direction::A, Direction::P),
            (Direction::S, Direction::I),
        ];
        let assignment = dominant_axes(self.index_to_world.matrix3);
        let mut out = [Direction::R; 3];
        for ((out, column), row) in out.iter_mut().zip(Axis::ALL).zip(assignment) {
            let along = self.index_to_world.matrix3.col(column.index())[row];
            let (positive, negative) = ends[row];
            *out = if along >= 0.0 { positive } else { negative };
        }
        Some(out)
    }

    /// How the slice across an axis lies on the screen under a convention.
    #[must_use]
    pub fn layout(&self, normal: Axis, convention: Convention) -> Layout {
        let stored = Layout::stored(normal);
        let Some(directions) = self.directions() else {
            return stored;
        };
        let at_the_right = match convention {
            Convention::Neurological => [Direction::R, Direction::A],
            Convention::Radiological => [Direction::L, Direction::P],
            Convention::AsStored => return stored,
        };
        // From top to bottom runs the line from head to feet. Axial slices do not have it;
        // there it is the line from front to back.
        let uprightness = |axis: Axis| match directions[axis.index()] {
            Direction::S | Direction::I => 2,
            Direction::A | Direction::P => 1,
            Direction::R | Direction::L => 0,
        };
        let [a, b] = normal.others();
        let (right, down) = if uprightness(a) > uprightness(b) { (b, a) } else { (a, b) };
        Layout {
            normal,
            right: ScreenAxis {
                axis: right,
                mirrored: !at_the_right.contains(&directions[right.index()]),
            },
            down: ScreenAxis {
                axis: down,
                mirrored: matches!(directions[down.index()], Direction::A | Direction::S),
            },
        }
    }

    /// The name of the slice across an axis, or `None` for data that is not in a patient.
    #[must_use]
    pub fn anatomy(&self, normal: Axis) -> Option<Anatomy> {
        self.directions().map(|directions| match directions[normal.index()] {
            Direction::S | Direction::I => Anatomy::Axial,
            Direction::A | Direction::P => Anatomy::Coronal,
            Direction::R | Direction::L => Anatomy::Sagittal,
        })
    }

    /// Where the left, right, top and bottom edge of a slice lie in the patient.
    #[must_use]
    pub fn edges(&self, layout: Layout) -> Option<[Direction; 4]> {
        let directions = self.directions()?;
        let ends = |run: ScreenAxis| {
            let rising = directions[run.axis.index()];
            let end = if run.mirrored { rising.opposite() } else { rising };
            [end.opposite(), end]
        };
        let ([left, right], [top, bottom]) = (ends(layout.right), ends(layout.down));
        Some([left, right, top, bottom])
    }
}

/// Gives every column of the matrix the world axis it mostly points along, each
/// world axis used once.
fn dominant_axes(m: DMat3) -> [usize; 3] {
    let mut used = [false; 3];
    let mut out = [0; 3];
    for (column, slot) in out.iter_mut().enumerate() {
        let direction = m.col(column).abs();
        let best = (0..3)
            .filter(|&row| !used[row])
            .max_by(|&a, &b| direction[a].total_cmp(&direction[b]).then(b.cmp(&a)))
            .unwrap_or(column);
        used[best] = true;
        *slot = best;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;
    use proptest::prelude::*;

    fn patient(m: DMat3, translation: DVec3) -> Space {
        Space {
            index_to_world: DAffine3::from_mat3_translation(m, translation),
            unit: Some("millimeter".to_owned()),
            frame: SpaceFrame::Patient,
        }
    }

    #[test]
    fn averaged_levels_sit_between_the_samples_they_average() {
        let level = LevelGeometry::averaged(UVec3::new(5, 8, 1), UVec3::new(2, 4, 1));
        assert_eq!(level.size, UVec3::new(3, 2, 1));
        assert_eq!(level.to_base(DVec3::ZERO), DVec3::new(0.5, 1.5, 0.0));
        assert_eq!(level.to_base(DVec3::splat(-0.5)), DVec3::splat(-0.5));
    }

    #[test]
    fn decimated_levels_name_the_plane_they_show() {
        // Contract C42, fixture 1: planes 1, 4 and 7 of 9 were kept.
        let level = LevelGeometry {
            size: UVec3::new(1, 1, 3),
            scale: DVec3::new(1.0, 1.0, 3.0),
            offset: DVec3::new(0.0, 0.0, 1.0),
        };
        let shown: Vec<_> = (0..9).map(|z| level.sample_at(Axis::Z, f64::from(z))).collect();
        let expected = [0, 0, 0, 1, 1, 1, 2, 2, 2].map(Some);
        assert_eq!(shown, expected);
        assert_eq!(level.sample_at(Axis::Z, 9.0), None);
    }

    #[test]
    fn cropped_levels_have_no_coverage_outside() {
        // Contract C42, fixture 2: planes 2, 4 and 6.
        let level = LevelGeometry {
            size: UVec3::new(1, 1, 3),
            scale: DVec3::new(1.0, 1.0, 2.0),
            offset: DVec3::new(0.0, 0.0, 2.0),
        };
        let at = |z| level.sample_at(Axis::Z, z);
        assert_eq!(
            [at(0.0), at(1.0), at(3.0), at(7.0), at(8.0)],
            [None, Some(0), Some(1), Some(2), None]
        );
    }

    #[test]
    fn strided_levels_keep_their_first_sample() {
        // Contract C41, fixture B: level 1 is every second of 13 samples.
        let level = LevelGeometry {
            size: UVec3::new(7, 1, 1),
            scale: DVec3::new(2.0, 1.0, 1.0),
            offset: DVec3::ZERO,
        };
        assert_eq!(level.to_base(DVec3::X * 2.0).x, 4.0);
    }

    #[test]
    fn spacing_comes_from_the_transform() {
        // Contract C50: the affine says 2 mm even if a header field says 1.
        let space =
            patient(DMat3::from_diagonal(DVec3::splat(2.0)), DVec3::new(-90.0, -126.0, -72.0));
        assert_eq!(space.spacing(), DVec3::splat(2.0));
        let world = space.index_to_world.transform_point3(DVec3::new(45.0, 63.0, 36.0));
        assert_eq!(world, DVec3::ZERO);
    }

    #[test]
    fn extents_below_one_unit_keep_their_shape() {
        // Contract C47.
        let space = Space::from_spacing(DVec3::new(0.001, 0.001, 0.004), None);
        let extent = DVec3::new(100.0, 50.0, 10.0) * space.spacing();
        let normalised = extent / extent.max_element();
        assert!((normalised - DVec3::new(1.0, 0.5, 0.4)).length() < 1e-12);
    }

    #[test]
    fn one_bad_spacing_does_not_spoil_the_others() {
        let space = Space::from_spacing(DVec3::new(0.5, f64::NAN, -1.0), None);
        assert_eq!(space.spacing(), DVec3::new(0.5, 1.0, 1.0));
    }

    #[test]
    fn storage_axes_get_patient_directions() {
        // Contract C49.
        use Direction::{A, I, L, R, S};
        let ras = patient(DMat3::from_diagonal(DVec3::splat(2.0)), DVec3::ZERO);
        assert_eq!(ras.directions(), Some([R, A, S]));
        let las = patient(DMat3::from_diagonal(DVec3::new(-2.0, 2.0, 2.0)), DVec3::ZERO);
        assert_eq!(las.directions(), Some([L, A, S]));
        let rai = patient(DMat3::from_diagonal(DVec3::new(1.0, 1.0, -1.0)), DVec3::ZERO);
        assert_eq!(rai.directions(), Some([R, A, I]));
        assert_eq!(Space::default().directions(), None);
    }

    #[test]
    fn oblique_axes_get_distinct_directions() {
        let turned = DMat3::from_quat(DQuat::from_rotation_x(0.7));
        let directions = patient(turned, DVec3::ZERO).directions().unwrap();
        assert_eq!(directions, [Direction::R, Direction::A, Direction::S]);
    }

    /// Every way to store a patient along the axes: which world axis each storage axis
    /// follows, and in which direction.
    fn all_orientations() -> Vec<Space> {
        let world = [DVec3::X, DVec3::Y, DVec3::Z];
        let orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        let mut out = Vec::new();
        for order in orders {
            for signs in 0..8 {
                let column = |i: usize| {
                    let sign = if signs >> i & 1 == 0 { 1.0 } else { -1.0 };
                    world[order[i]] * sign * [0.5, 0.7, 3.0][i]
                };
                out.push(patient(DMat3::from_cols(column(0), column(1), column(2)), DVec3::ZERO));
            }
        }
        out
    }

    #[test]
    fn patients_are_upright_however_they_are_stored() {
        use Direction::{A, I, L, P, R, S};
        for space in all_orientations() {
            for normal in Axis::ALL {
                let edges = |convention| {
                    let layout = space.layout(normal, convention);
                    assert_eq!(layout.normal, normal);
                    assert_ne!(layout.right.axis, layout.down.axis);
                    assert!(layout.axes().iter().all(|a| a.axis != normal));
                    space.edges(layout).unwrap()
                };
                let (neuro, radio) = match space.anatomy(normal).unwrap() {
                    Anatomy::Axial => ([L, R, A, P], [R, L, A, P]),
                    Anatomy::Coronal => ([L, R, S, I], [R, L, S, I]),
                    Anatomy::Sagittal => ([P, A, S, I], [A, P, S, I]),
                };
                assert_eq!(edges(Convention::Neurological), neuro, "{:?}", space.directions());
                assert_eq!(edges(Convention::Radiological), radio, "{:?}", space.directions());
            }
        }
    }

    #[test]
    fn nothing_is_turned_without_a_patient_or_on_request() {
        let turned = patient(DMat3::from_cols(DVec3::Z, DVec3::X, DVec3::Y), DVec3::ZERO);
        for normal in Axis::ALL {
            let stored = Layout::stored(normal);
            assert_eq!(turned.layout(normal, Convention::AsStored), stored);
            assert_ne!(turned.layout(normal, Convention::Neurological), stored);
            assert_eq!(Space::default().layout(normal, Convention::Radiological), stored);
        }
        assert_eq!(Space::default().edges(Layout::stored(Axis::Z)), None);
        assert_eq!(Space::default().anatomy(Axis::Z), None);
    }

    proptest! {
        #[test]
        fn levels_round_trip(
            scale in 0.5_f64..64.0, offset in -8.0_f64..32.0, index in -10.0_f64..1e5,
        ) {
            let level = LevelGeometry {
                size: UVec3::splat(4),
                scale: DVec3::splat(scale),
                offset: DVec3::splat(offset),
            };
            let there_and_back = level.from_base(level.to_base(DVec3::splat(index)));
            prop_assert!((there_and_back.x - index).abs() < 1e-6);
        }

        #[test]
        fn a_covered_position_lies_inside_its_sample(
            size in 1_u32..50, scale in 1.0_f64..9.0, offset in -3.0_f64..9.0, base in -20.0_f64..500.0,
        ) {
            let level = LevelGeometry {
                size: UVec3::splat(size),
                scale: DVec3::splat(scale),
                offset: DVec3::splat(offset),
            };
            if let Some(i) = level.sample_at(Axis::Y, base) {
                let center = level.to_base(DVec3::splat(f64::from(i))).y;
                prop_assert!((base - center).abs() <= scale * (0.5 + num::EDGE) + 1e-9);
            } else {
                let [low, high] = [-0.5, f64::from(size) - 0.5].map(|edge| offset + scale * edge);
                prop_assert!(base < low || base > high);
            }
        }
    }
}
