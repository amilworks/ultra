//! What a renderer is asked to draw, as plain data.
//!
//! The planner decides everything that depends on the view: which level, which bricks,
//! where the pixels lie and how codes become colours. A renderer evaluates a [`Frame`] and
//! decides nothing. `docs/picture.md` defines the result.
//!
//! Positions are in `f64`. Shaders have only `f32`, so a renderer passes the positions of a
//! slice on as [`Fixed`] numbers, and those of a volume relative to a sample nearby.
//!
//! [`Fixed`]: crate::fixed::Fixed

use bytemuck::{Pod, Zeroable};
use lens_core::{
    BrickShape, Layout, VoxelType,
    color::Rgb,
    glam::{DMat3, DVec2, DVec3, Mat3, UVec2, UVec3, Vec2},
    num,
    view::{ChannelColor, Mixing, Projection, VolumeMode},
};

/// GPU memory for bricks: one 3D texture, divided into pages.
///
/// A page holds bricks of one size. Slices and cubes share the texture that way, and
/// whichever is in use gets the memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasSpec {
    /// Pages along each axis of the texture.
    pub pages: UVec3,
    /// The sample type.
    pub voxel: VoxelType,
}

impl AtlasSpec {
    /// Size of a page in samples.
    pub const PAGE: UVec3 = UVec3::new(256, 256, 64);
    /// The longest edge of the texture that a [`PageEntry`] can address.
    pub const MAX_EDGE: u32 = 4096;

    /// Number of pages.
    #[must_use]
    pub fn page_count(&self) -> u32 {
        self.pages.x * self.pages.y * self.pages.z
    }

    /// Size of the texture in samples.
    #[must_use]
    pub fn texture_size(&self) -> UVec3 {
        self.pages * Self::PAGE
    }

    /// Memory for one page.
    #[must_use]
    pub fn page_bytes(voxel: VoxelType) -> u64 {
        num::volume(Self::PAGE) * voxel.size() as u64
    }

    /// Bricks of a shape in one page, per axis of the texture.
    #[must_use]
    pub fn slots(brick: BrickShape) -> UVec3 {
        Self::PAGE / brick.stored_size()
    }

    /// The first sample of a slot in the texture. Pages and the slots in a page are counted
    /// x first, then y, then z.
    #[must_use]
    pub fn origin(&self, page: u32, slot: u32, brick: BrickShape) -> UVec3 {
        let place = |index: u32, grid: UVec3| {
            let row = index / grid.x;
            UVec3::new(index % grid.x, row % grid.y, row / grid.y)
        };
        place(page, self.pages) * Self::PAGE + place(slot, Self::slots(brick)) * brick.stored_size()
    }
}

/// Where the samples of one brick are. One cell of a [`Pass::pages`] table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct PageEntry {
    /// Bits 0–1: state. Bits 8–15: peak.
    word: u32,
    /// The first sample in the atlas: a quarter of x in bits 0–9, a quarter of y in bits
    /// 10–19, z in bits 20–31. For a constant brick its value: `f32` bits, or the label
    /// itself for `U32`.
    place: u32,
}

/// The decoded state of a [`PageEntry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    /// Not in memory. The next coarser level is used instead.
    Unmapped,
    /// Its first sample is here in the atlas.
    Resident(UVec3),
    /// Every sample has the same code. It takes no memory.
    Constant(u32),
    /// Every sample is missing.
    Missing,
}

impl PageEntry {
    /// The brick is not in memory.
    pub const UNMAPPED: Self = Self { word: 0, place: 0 };
    /// Every sample of the brick is missing.
    pub const MISSING: Self = Self { word: 3, place: 0 };

    const fn with(state: u32, peak: u8, place: u32) -> Self {
        Self { word: state | (peak as u32) << 8, place }
    }

    /// The brick starts at `origin` in the atlas, x and y being multiples of 4.
    #[must_use]
    pub fn resident(origin: UVec3, peak: u8) -> Self {
        debug_assert!(origin.cmplt(UVec3::splat(AtlasSpec::MAX_EDGE)).all());
        debug_assert!(origin.x.is_multiple_of(4) && origin.y.is_multiple_of(4));
        Self::with(1, peak, (origin.x / 4) | ((origin.y / 4) << 10) | (origin.z << 20))
    }

    /// Every sample has the code `value`.
    #[must_use]
    pub const fn constant(value: f32, peak: u8) -> Self {
        Self::with(2, peak, value.to_bits())
    }

    /// Every sample is this label.
    #[must_use]
    pub const fn constant_label(label: u32) -> Self {
        Self::with(2, if label == 0 { 0 } else { 255 }, label)
    }

    /// What the entry says.
    #[must_use]
    pub const fn page(self) -> Page {
        let place = self.place;
        match self.word & 3 {
            0 => Page::Unmapped,
            1 => Page::Resident(UVec3::new(
                (place & 1023) * 4,
                (place >> 10 & 1023) * 4,
                place >> 20,
            )),
            2 => Page::Constant(place),
            _ => Page::Missing,
        }
    }

    /// What no sample of the brick exceeds, rounded up to a multiple of 1/255, for volumes.
    /// In a projection it is the place in the channel's window, because the rest of the tone
    /// comes after the projection. In the other modes it is the brightness.
    #[must_use]
    pub const fn peak(self) -> u8 {
        let [_, peak, ..] = self.word.to_le_bytes();
        peak
    }
}

/// The part of one level's brick grid that a pass may read.
///
/// The entry of brick `b` of channel `c` is at
/// `first + c · (dims.x · dims.y · dims.z) + ((b.z - min.z) · dims.y + (b.y - min.y)) · dims.x + (b.x - min.x)`
/// in [`Pass::pages`]. A brick outside the window is unmapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageWindow {
    /// The level, for whoever reads a frame.
    pub level: u32,
    /// The first brick, per axis.
    pub min: UVec3,
    /// Bricks per axis.
    pub dims: UVec3,
    /// Index of the first entry.
    pub first: u32,
    /// Samples in the whole level, per axis.
    pub size: UVec3,
}

impl PageWindow {
    /// Entries for one channel.
    #[must_use]
    pub fn stride(&self) -> u32 {
        self.dims.x * self.dims.y * self.dims.z
    }

    /// Index of a brick's entry, or `None` outside the window. `channel` counts the
    /// channels of the pass.
    #[must_use]
    pub fn index(&self, channel: u32, brick: UVec3) -> Option<u32> {
        if brick.cmplt(self.min).any() || brick.cmpge(self.min + self.dims).any() {
            return None;
        }
        let local = brick - self.min;
        let cell = (local.z * self.dims.y + local.y) * self.dims.x + local.x;
        Some(self.first + channel * self.stride() + cell)
    }
}

/// How one channel's codes become colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channel {
    /// The code drawn as 0, as the sum of two numbers. The first is the nearest `f32`.
    /// Subtracting it from a code first keeps narrow windows on large values exact.
    pub zero: [f32; 2],
    /// `n = clamp((code - zero) · gain, 0, 1)`. Negative when a higher code is a lower
    /// physical value; the largest physical value is then the smallest code.
    pub gain: f32,
    /// `1 / gamma`.
    pub exponent: f32,
    /// Swap dark and bright.
    pub invert: bool,
    /// Colours from dark to bright.
    pub color: ChannelColor,
    /// Whether a value outside of the window has the colour of a mark. Never in a volume.
    pub marks: bool,
    /// Whether every sample is compared with the window, which has no width, before anything is
    /// averaged: 1 above and 0 otherwise. Never in a volume.
    pub compares: bool,
}

/// How samples are read between their centres.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// The sample that covers the position. In a slice with more than one sample per pixel
    /// it means the average over the pixel, as for [`Self::Linear`], unless the samples are
    /// labels.
    Nearest,
    /// Linear, exact.
    Linear,
    /// Linear, for previews. In a volume the GPU's own filter is used where the sample type
    /// allows it, whose weights have only 8 bits. In a slice a pixel never averages more than
    /// one sample's width, however many it covers, so that the work has a limit.
    Fast,
}

impl Filter {
    /// The box that a pixel of a slice averages along one axis, in samples. The pixel is
    /// `pixel` samples wide. 0 stands for the nearest sample.
    #[must_use]
    pub fn width(self, pixel: f64) -> f64 {
        match self {
            Self::Nearest if pixel.abs() <= 1.0 + num::EDGE => 0.0,
            Self::Nearest | Self::Linear => pixel.abs().max(1.0),
            Self::Fast => 1.0,
        }
    }
}

/// Where the pixels of a slice lie on a grid of samples.
///
/// The index coordinate of pixel `(x, y)`, counted from the corner of the pass, is
/// `corner + step · (x + ½, y + ½)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneGrid {
    /// The coordinate of the pass's corner, along the axes to the right and down.
    pub corner: DVec2,
    /// Samples per pixel. Negative when the axis is mirrored.
    pub step: DVec2,
    /// Samples of the grid.
    pub size: UVec2,
}

impl PlaneGrid {
    /// The pixels that show data: those whose centre lies on the grid. `pixels` is the
    /// size of the pass.
    #[must_use]
    pub fn covered(&self, pixels: UVec2) -> Rect {
        let axis = |i: usize| {
            let (step, end) = (self.step[i], f64::from(self.size[i]) - 0.5);
            // Pixels up to the one whose centre reaches an edge of the grid.
            let before = |edge: f64| {
                let reached = |x: u32| {
                    let at = self.corner[i] + step * (f64::from(x) + 0.5) + num::EDGE;
                    if step > 0.0 { at >= edge } else { at < edge }
                };
                let (mut low, mut high) = (0, pixels[i]);
                while low < high {
                    let middle = low + (high - low) / 2;
                    if reached(middle) { high = middle } else { low = middle + 1 }
                }
                low
            };
            if step > 0.0 { (before(-0.5), before(end)) } else { (before(end), before(-0.5)) }
        };
        let ((left, right), (top, bottom)) = (axis(0), axis(1));
        Rect {
            min: UVec2::new(left, top),
            size: UVec2::new(right.saturating_sub(left), bottom.saturating_sub(top)),
        }
    }
}

/// One level of a slice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneLevel {
    /// Where the pixels lie in the level.
    pub grid: PlaneGrid,
    /// The first sample along the normal.
    pub first: u32,
    /// Samples along the normal, at least one.
    pub count: u32,
    /// Weights of the first and the last sample in a mean; those between have 1.
    pub ends: Vec2,
}

/// A slice or slab.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanePass {
    /// Which axes run to the right, down and across.
    pub layout: Layout,
    /// Where the pixels lie in level 0. It decides which ones show data.
    pub base: PlaneGrid,
    /// One entry for every entry of [`Pass::windows`].
    pub levels: Vec<PlaneLevel>,
    /// How several samples along the normal are combined.
    pub projection: Projection,
    /// Every how-manieth sample along the normal is read. 1 in the exact picture.
    pub every: u32,
}

/// Rays in the index coordinates of the pass's first level. A point `(x, y)` in pixels,
/// counted from the corner of the pass, has the ray `origin + x · origin_du + y · origin_dv`,
/// `direction + x · direction_du + y · direction_dv`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rays {
    /// A point on the first ray.
    pub origin: DVec3,
    /// Its change per pixel to the right.
    pub origin_du: DVec3,
    /// Its change per pixel down.
    pub origin_dv: DVec3,
    /// Direction of the first ray.
    pub direction: DVec3,
    /// Its change per pixel to the right.
    pub direction_du: DVec3,
    /// Its change per pixel down.
    pub direction_dv: DVec3,
}

impl Rays {
    /// Start and direction of the ray at a point of the picture.
    #[must_use]
    pub fn at(&self, pixel: DVec2) -> (DVec3, DVec3) {
        (
            self.origin + self.origin_du * pixel.x + self.origin_dv * pixel.y,
            self.direction + self.direction_du * pixel.x + self.direction_dv * pixel.y,
        )
    }

    /// The rays of a part of the picture that is drawn `fineness` times as finely. Its pixels
    /// are the rays of the pixel `min`, and of those to the right of it and below.
    #[must_use]
    pub fn part(&self, min: UVec2, fineness: u32) -> Self {
        let (origin, direction) = self.at(min.as_dvec2());
        let n = f64::from(fineness.max(1));
        Self {
            origin,
            origin_du: self.origin_du / n,
            origin_dv: self.origin_dv / n,
            direction,
            direction_du: self.direction_du / n,
            direction_dv: self.direction_dv / n,
        }
    }
}

/// One level of a volume. The index coordinate in it is `scale · q + offset`, where `q` is
/// the coordinate in the pass's first level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumeLevel {
    /// Samples of this level per sample of the first.
    pub scale: DVec3,
    /// Coordinate of the first level's sample 0.
    pub offset: DVec3,
    /// The first sample in the visible box, per axis. Those before it are never read.
    pub first: UVec3,
    /// The last sample in the visible box, per axis. Those behind it are never read.
    pub last: UVec3,
}

/// A volume.
#[derive(Clone, Debug, PartialEq)]
pub struct VolumePass {
    /// One entry for every entry of [`Pass::windows`].
    pub levels: Vec<VolumeLevel>,
    /// The rays.
    pub rays: Rays,
    /// Rays per pixel along each axis, from 1 to 8. Maximum and mean are taken over all of
    /// them; in the other modes the pixel is the average of their colours.
    pub rays_per_pixel: u32,
    /// Whether rays start at the eye, where `t` is 0, and not in front of the data.
    pub from_eye: bool,
    /// Lower corner of the visible box, in coordinates of the first level.
    pub low: DVec3,
    /// Upper corner.
    pub high: DVec3,
    /// The samples of the first level that the cuts through the data show, on the faces
    /// `x low, x high, y low, …`. `None` for a face that is not a cut or not shown.
    pub faces: [Option<u32>; 6],
    /// How rays are evaluated.
    pub mode: VolumeMode,
    /// Distance between the planes at which a ray is evaluated, in samples along its main
    /// axis: `½` for an exact picture, 1 for an exact mean, more for a preview.
    pub plane_distance: f32,
    /// Optical depth of the brightest matter per world unit.
    pub extinction: f32,
    /// Brightness below which matter is invisible.
    pub floor: f32,
    /// Brightness of the surface.
    pub threshold: f32,
    /// Strength of the light.
    pub lighting: f32,
    /// The finest sample distance of level 0, in world units.
    pub finest: f32,
    /// Carries a direction from the first level to the world.
    pub to_world: Mat3,
    /// Carries a gradient from the first level to the world.
    pub gradient_to_world: Mat3,
}

impl VolumePass {
    /// Distance between the planes of an exact picture: see [`Self::plane_distance`].
    #[must_use]
    pub const fn distance(mode: VolumeMode) -> f32 {
        match mode {
            VolumeMode::Mean => 1.0,
            VolumeMode::Maximum | VolumeMode::Composite | VolumeMode::Surface => 0.5,
        }
    }

    /// The pixels that show the visible box, and at most two more on every side. `pixels` is
    /// the size of the pass.
    #[must_use]
    pub fn covered(&self, pixels: UVec2) -> Rect {
        let whole = Rect { min: UVec2::ZERO, size: pixels };
        // A corner is `origin + x · du + y · dv + t · direction`. In a perspective view `du` and
        // `dv` are those of the direction, and `x` and `y` come out multiplied by `t`.
        let Rays { origin, origin_du, origin_dv, direction, direction_du, direction_dv } =
            self.rays;
        let (du, dv) =
            if self.from_eye { (direction_du, direction_dv) } else { (origin_du, origin_dv) };
        let to_pixels = DMat3::from_cols(du, dv, direction).inverse();
        let (mut low, mut high) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
        for corner in 0..8 {
            let face = |axis: usize| {
                if corner >> axis & 1 == 0 { self.low[axis] } else { self.high[axis] }
            };
            let at = to_pixels * (DVec3::new(face(0), face(1), face(2)) - origin);
            let place = if self.from_eye { at.truncate() / at.z } else { at.truncate() };
            // What reaches behind the eye can be anywhere.
            if !place.is_finite() || (self.from_eye && at.z <= 0.0) {
                return whole;
            }
            (low, high) = (low.min(place), high.max(place));
        }
        let end = pixels.as_dvec2();
        let min = (low.floor() - 1.0).clamp(DVec2::ZERO, end).as_uvec2();
        let max = (high.ceil() + 1.0).clamp(DVec2::ZERO, end).as_uvec2();
        Rect { min, size: max.saturating_sub(min) }
    }
}

/// What a pass draws.
#[derive(Clone, Debug, PartialEq)]
#[expect(clippy::large_enum_variant, reason = "a frame has at most a handful of them")]
pub enum PassKind {
    /// A slice or slab.
    Plane(PlanePass),
    /// A volume.
    Volume(VolumePass),
}

/// A rectangle in device pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    /// Left and top edge.
    pub min: UVec2,
    /// Width and height.
    pub size: UVec2,
}

/// One viewport, complete in itself. Two equal passes give equal pictures, as long as
/// the places they name hold the same bricks.
#[derive(Clone, Debug, PartialEq)]
pub struct Pass {
    /// The viewport's number in the stage.
    pub id: u32,
    /// Where on the canvas.
    pub rect: Rect,
    /// Colour where there is no data.
    pub background: Rgb,
    /// Colour in slices where there is no value: data that has not arrived, and samples
    /// without one.
    pub pending: Rgb,
    /// How the source is cut into the bricks that the page entries stand for.
    pub brick: BrickShape,
    /// Page windows, the wanted level first, then coarser ones in order. Empty if there is
    /// nothing to show.
    pub windows: Vec<PageWindow>,
    /// The entries of all windows.
    pub pages: Vec<PageEntry>,
    /// Visible channels, in drawing order. Empty shows the background.
    pub channels: Vec<Channel>,
    /// How channels are combined.
    pub mixing: Mixing,
    /// Whether codes are labels.
    pub labels: bool,
    /// The file's code for "no data" among whole numbers. Bricks have it as
    /// [`VoxelType::no_data`](lens_core::VoxelType::no_data) says. Floats carry their own mark.
    pub no_data: Option<f64>,
    /// How samples are read between their centres.
    pub filter: Filter,
    /// The view itself.
    pub kind: PassKind,
}

/// A viewport without a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ground {
    /// Where on the canvas.
    pub rect: Rect,
    /// Its colour.
    pub color: Rgb,
}

/// A line over the picture, in device pixels from the corner of the canvas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    /// One end.
    pub from: Vec2,
    /// The other end.
    pub to: Vec2,
    /// Width in device pixels.
    pub width: f32,
    /// Colour.
    pub color: Rgb,
    /// Opacity, 0 to 1.
    pub opacity: f32,
    /// The line is cut off at the edges of this rectangle.
    pub clip: Rect,
}

/// One picture.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Frame {
    /// The canvas in device pixels.
    pub size: UVec2,
    /// Colour outside all viewports.
    pub background: Rgb,
    /// The viewports, as they look before there is a picture.
    pub grounds: Vec<Ground>,
    /// The pictures.
    pub passes: Vec<Pass>,
    /// Lines on top.
    pub lines: Vec<Line>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use lens_core::Axis;
    use proptest::prelude::*;
    use std::collections::BTreeSet;

    #[test]
    fn a_part_of_a_picture_has_the_same_rays() {
        let rays = Rays {
            origin: DVec3::new(1.0, 2.0, 3.0),
            origin_du: DVec3::new(0.5, 0.0, 0.25),
            origin_dv: DVec3::new(0.0, 0.75, -0.5),
            direction: DVec3::new(0.1, 0.2, 0.9),
            direction_du: DVec3::new(0.01, 0.0, 0.0),
            direction_dv: DVec3::new(0.0, 0.03, 0.0),
        };
        // The third ray from the left and the second from the top, of 4 x 4 in the pixel (7, 5).
        let (origin, direction) = rays.part(UVec2::new(7, 5), 4).at(DVec2::new(2.5, 1.5));
        let (same_origin, same_direction) = rays.at(DVec2::new(7.625, 5.375));
        assert!(origin.distance(same_origin) < 1e-12);
        assert!(direction.distance(same_direction) < 1e-12);
    }

    #[test]
    fn slots_fill_the_atlas_without_overlap() {
        let atlas = AtlasSpec { pages: UVec3::new(3, 1, 2), voxel: VoxelType::U16 };
        assert_eq!(AtlasSpec::page_bytes(atlas.voxel), 8 << 20);
        let shapes = [
            BrickShape::from_log2(5, 5, 5).unwrap(),
            BrickShape::from_log2(6, 6, 4).unwrap(),
            BrickShape::planar(Axis::X),
        ];
        for brick in shapes {
            let slots = AtlasSpec::slots(brick).element_product();
            let origins: BTreeSet<_> = (0..atlas.page_count())
                .flat_map(|page| (0..slots).map(move |slot| (page, slot)))
                .map(|(page, slot)| atlas.origin(page, slot, brick))
                .map(|origin| {
                    assert!((origin % brick.stored_size()).cmpeq(UVec3::ZERO).all());
                    let end = origin + brick.stored_size();
                    assert!(end.cmple(atlas.texture_size()).all());
                    origin.to_array()
                })
                .collect();
            assert_eq!(u32::try_from(origins.len()).unwrap(), atlas.page_count() * slots);
            assert_eq!(u64::from(slots) * brick.voxels(), num::volume(AtlasSpec::PAGE));
        }
    }

    #[test]
    fn entries_say_what_they_were_given() {
        assert_eq!(PageEntry::UNMAPPED.page(), Page::Unmapped);
        assert_eq!(PageEntry::MISSING.page(), Page::Missing);
        assert_eq!(PageEntry::constant(-3.5, 7).page(), Page::Constant((-3.5_f32).to_bits()));
        assert_eq!(PageEntry::constant(-3.5, 7).peak(), 7);
        assert_eq!(PageEntry::constant_label(9).page(), Page::Constant(9));
        assert_eq!(PageEntry::constant_label(0).peak(), 0);
    }

    proptest! {
        #[test]
        fn resident_entries_keep_place_and_peak(
            x in 0_u32..1024, y in 0_u32..1024, z in 0_u32..4096, peak: u8,
        ) {
            let origin = UVec3::new(x * 4, y * 4, z);
            let entry = PageEntry::resident(origin, peak);
            prop_assert_eq!(entry.page(), Page::Resident(origin));
            prop_assert_eq!(entry.peak(), peak);
        }

        /// The covered pixels are exactly those that the definition lets show data.
        #[test]
        fn pixels_beside_the_data_are_known_as_whole_numbers(
            corner in -300.0_f64..300.0, step in prop_oneof![
                0.01_f64..20.0, Just(1.0), Just(0.5), Just(2.0),
            ],
            snapped: bool, mirrored: bool, size in 1_u32..500, pixels in 0_u32..400,
        ) {
            let corner = if snapped { corner.round() - 0.5 } else { corner };
            let step = if mirrored { -step } else { step };
            let grid = PlaneGrid {
                corner: DVec2::new(corner, 0.0),
                step: DVec2::new(step, 1.0),
                size: UVec2::new(size, 1),
            };
            let covered = grid.covered(UVec2::new(pixels, 1));
            for x in 0..pixels {
                let p = corner + step * (f64::from(x) + 0.5) + num::EDGE;
                let shows_data = p >= -0.5 && p < f64::from(size) - 0.5;
                let inside = x >= covered.min.x && x < covered.min.x + covered.size.x;
                prop_assert_eq!(inside, shows_data, "pixel {}", x);
            }
        }
    }

    #[test]
    fn windows_index_every_brick_once() {
        let window = PageWindow {
            level: 0,
            min: UVec3::new(2, 0, 1),
            dims: UVec3::new(3, 2, 2),
            first: 100,
            size: UVec3::splat(1000),
        };
        let mut seen = Vec::new();
        for channel in 0..2 {
            for z in 0..4 {
                for y in 0..4 {
                    for x in 0..8 {
                        seen.extend(window.index(channel, UVec3::new(x, y, z)));
                    }
                }
            }
        }
        assert_eq!(seen, (100..124).collect::<Vec<_>>());
    }
}
