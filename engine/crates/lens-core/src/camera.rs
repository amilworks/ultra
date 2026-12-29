//! Cameras: what part of the data each pixel shows.
//!
//! Cameras are stated in **logical pixels** (CSS pixels), so a view looks the same
//! on every screen. [`PlaneCamera::frame`] and [`VolumeCamera::rays`] turn them into
//! the device pixels that a renderer fills.
//!
//! Pixel coordinates are continuous: pixel `i` covers `[i, i + 1)` and its centre is
//! at `i + 0.5`.

use glam::{DAffine3, DMat3, DQuat, DVec2, DVec3, UVec3};
use serde::{Deserialize, Serialize};

use crate::geometry::{Axis, Layout, Space, SpaceFrame};

/// The size of a viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Extent {
    /// Width and height in logical pixels.
    pub logical: DVec2,
    /// Device pixels per logical pixel.
    pub pixel_ratio: f64,
}

impl Extent {
    /// Width and height in device pixels.
    #[must_use]
    pub fn device(&self) -> DVec2 {
        self.logical * self.pixel_ratio
    }
}

/// Looks at one slice that runs along two storage axes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaneCamera {
    /// The axis the slice is perpendicular to.
    pub normal: Axis,
    /// The level-0 index coordinate in the middle of the viewport. The component
    /// along `normal` is ignored: the view's focus chooses the slice.
    pub center: DVec3,
    /// World units per logical pixel, the same in both directions.
    pub scale: f64,
}

/// Which sample every device pixel of a slice shows, in level-0 index coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlaneFrame {
    /// The position at pixel coordinate (0, 0), the outer corner of the first pixel.
    pub origin: DVec3,
    /// The step from one pixel to the next one on the right.
    pub du: DVec3,
    /// The step from one pixel to the next one below.
    pub dv: DVec3,
}

impl PlaneFrame {
    /// The position under a pixel coordinate.
    #[must_use]
    pub fn at(&self, pixel: DVec2) -> DVec3 {
        self.origin + self.du * pixel.x + self.dv * pixel.y
    }

    /// The pixel coordinate of a position, after dropping it onto the slice.
    #[must_use]
    pub fn project(&self, base: DVec3) -> DVec2 {
        let d = base - self.origin;
        DVec2::new(
            d.dot(self.du) / self.du.length_squared(),
            d.dot(self.dv) / self.dv.length_squared(),
        )
    }
}

impl PlaneCamera {
    /// Shows a whole slice, `margin` of 1 filling the viewport exactly.
    #[must_use]
    pub fn fit(layout: Layout, space: &Space, size: UVec3, extent: Extent, margin: f64) -> Self {
        let world = layout.pick(size.as_dvec3() * space.spacing());
        let scale = (world / extent.logical.max(DVec2::ONE)).max_element() * margin;
        Self {
            normal: layout.normal,
            center: (size.as_dvec3() - 1.0) / 2.0,
            scale: if scale > 0.0 && scale.is_finite() { scale } else { 1.0 },
        }
    }

    /// The zoom at which one device pixel is one sample along the finer axis.
    #[must_use]
    pub fn native_scale(normal: Axis, space: &Space, pixel_ratio: f64) -> f64 {
        Layout::stored(normal).pick(space.spacing()).min_element() * pixel_ratio
    }

    /// The samples under each device pixel. `slice` is the level-0 index across the slice.
    ///
    /// When a pixel is a whole number of samples, or a sample a whole number of
    /// pixels, the frame is moved by less than a pixel so that their edges meet. At
    /// 100 % every pixel then shows exactly one sample, and at 50 % exactly one sample
    /// of a level that averages pairs.
    #[must_use]
    pub fn frame(&self, space: &Space, extent: Extent, slice: f64, layout: Layout) -> PlaneFrame {
        let spacing = space.spacing();
        let device = extent.device().to_array();
        let mut origin = layout.normal.unit() * slice;
        let mut steps = [DVec3::ZERO; 2];
        for ((run, pixels), out) in layout.axes().into_iter().zip(device).zip(&mut steps) {
            let i = run.axis.index();
            let size = self.scale / extent.pixel_ratio / spacing[i];
            let step = if run.mirrored { -size } else { size };
            origin[i] = align(self.center[i] - step * pixels / 2.0, size);
            *out = run.axis.unit() * step;
        }
        let [du, dv] = steps;
        PlaneFrame { origin, du, dv }
    }

    /// Moves the picture with the pointer.
    pub fn pan(&mut self, space: &Space, layout: Layout, delta: DVec2) {
        let spacing = space.spacing();
        for (run, moved) in layout.axes().into_iter().zip(delta.to_array()) {
            let i = run.axis.index();
            let moved = moved * self.scale / spacing[i];
            self.center[i] -= if run.mirrored { -moved } else { moved };
        }
    }

    /// Enlarges by `factor` and keeps the sample under `anchor` where it is.
    /// `anchor` is measured from the middle of the viewport.
    pub fn zoom(&mut self, space: &Space, layout: Layout, factor: f64, anchor: DVec2) {
        if !(factor.is_finite() && factor > 0.0) {
            return;
        }
        let before = self.scale;
        self.scale = before / factor;
        // The anchor moves outwards as the picture grows; panning brings it back.
        self.pan(space, layout, anchor * (1.0 - before / self.scale));
    }
}

/// Moves a pixel edge at index position `edge` so that pixels of `size` samples and
/// samples share edges, if one is a multiple of the other.
///
/// Pixels of `n` samples get their edges at multiples of `n` samples from the edge of the
/// data. That is where a level that averages blocks of `n` has its samples.
fn align(edge: f64, size: f64) -> f64 {
    let whole = |x: f64| (x - x.round()).abs() < 1e-6 * x.abs().max(1.0) && x.round() >= 1.0;
    let unit = if whole(size) {
        size.round()
    } else if whole(1.0 / size) {
        1.0 / (1.0 / size).round()
    } else {
        return edge;
    };
    ((edge + 0.5) / unit).round() * unit - 0.5
}

/// Looks at the whole volume from outside.
///
/// The view is parallel by default. A scale bar is then right at every depth, and
/// one resolution level suits the whole picture.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VolumeCamera {
    /// Turns the camera's right, down and forward directions into world directions.
    pub orientation: DQuat,
    /// The world position in the middle of the viewport.
    pub center: DVec3,
    /// World units per logical pixel at `center`.
    pub scale: f64,
    /// Vertical field of view in degrees, from 1 to 120. Everything else is a parallel view.
    #[serde(default)]
    pub field_of_view: Option<f64>,
}

/// Standard directions to look from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Viewpoint {
    /// As the slices lie, or the front of a patient.
    Front,
    /// From above, or from the patient's head.
    Top,
    /// From the side, or from the patient's left.
    Side,
    /// Front, turned so that all three axes can be seen.
    Tilted,
}

impl Viewpoint {
    /// All of them.
    pub const ALL: [Self; 4] = [Self::Front, Self::Top, Self::Side, Self::Tilted];
}

/// The ray behind every device pixel, in level-0 index coordinates.
///
/// The ray at pixel `(x, y)` is `position(t) = o + t * d` with
/// `o = origin + x * origin_du + y * origin_dv` and
/// `d = direction + x * direction_du + y * direction_dv`.
///
/// In a parallel view `t` is a distance in world units from the plane through the
/// centre of the view. In a perspective view `t` is 0 at the eye and 1 on that plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayFrame {
    /// Start of the ray at pixel coordinate (0, 0).
    pub origin: DVec3,
    /// Change of the start per pixel to the right.
    pub origin_du: DVec3,
    /// Change of the start per pixel down.
    pub origin_dv: DVec3,
    /// Direction of the ray at pixel coordinate (0, 0).
    pub direction: DVec3,
    /// Change of the direction per pixel to the right.
    pub direction_du: DVec3,
    /// Change of the direction per pixel down.
    pub direction_dv: DVec3,
}

impl RayFrame {
    /// Start and direction of the ray at a pixel coordinate.
    #[must_use]
    pub fn at(&self, pixel: DVec2) -> (DVec3, DVec3) {
        (
            self.origin + self.origin_du * pixel.x + self.origin_dv * pixel.y,
            self.direction + self.direction_du * pixel.x + self.direction_dv * pixel.y,
        )
    }
}

impl VolumeCamera {
    /// Radians of rotation per logical pixel of drag.
    const ORBIT_SPEED: f64 = 0.007;

    /// The orientation for a standard viewpoint.
    #[must_use]
    pub fn orientation_for(frame: SpaceFrame, viewpoint: Viewpoint) -> DQuat {
        // Columns: right, down, forward. Every triple is right-handed, so nothing is
        // ever mirrored.
        let basis =
            |right, down, forward| DQuat::from_mat3(&DMat3::from_cols(right, down, forward));
        let front = match frame {
            SpaceFrame::Image => DQuat::IDENTITY,
            SpaceFrame::Patient => basis(DVec3::NEG_X, DVec3::NEG_Z, DVec3::NEG_Y),
        };
        match (viewpoint, frame) {
            (Viewpoint::Front, _) => front,
            (Viewpoint::Top, SpaceFrame::Image) => basis(DVec3::X, DVec3::NEG_Z, DVec3::Y),
            (Viewpoint::Top, SpaceFrame::Patient) => basis(DVec3::X, DVec3::NEG_Y, DVec3::NEG_Z),
            (Viewpoint::Side, SpaceFrame::Image) => basis(DVec3::NEG_Z, DVec3::Y, DVec3::X),
            (Viewpoint::Side, SpaceFrame::Patient) => basis(DVec3::NEG_Y, DVec3::NEG_Z, DVec3::X),
            (Viewpoint::Tilted, _) => {
                (front * DQuat::from_rotation_y(-0.6) * DQuat::from_rotation_x(-0.45)).normalize()
            }
        }
    }

    /// The standard viewpoint that the volume is seen from. `None` if it was turned by hand.
    #[must_use]
    pub fn viewpoint(&self, frame: SpaceFrame) -> Option<Viewpoint> {
        Viewpoint::ALL.into_iter().find(|&viewpoint| {
            // Two opposite quaternions are the same orientation. The limit is about a hundredth
            // of what a drag by one pixel turns.
            let cosine = self.orientation.dot(Self::orientation_for(frame, viewpoint)).abs();
            cosine > 1.0 - 1e-9
        })
    }

    /// Shows the whole volume from a viewpoint. It stays in view when it is turned.
    #[must_use]
    pub fn fit(
        space: &Space,
        size: UVec3,
        extent: Extent,
        viewpoint: Viewpoint,
        margin: f64,
    ) -> Self {
        let orientation = Self::orientation_for(space.frame, viewpoint);
        let camera = Self { orientation, center: DVec3::ZERO, scale: 1.0, field_of_view: None };
        camera.refitted(space, size, extent, margin)
    }

    /// Shows the whole volume from the same angle as this camera.
    #[must_use]
    pub fn refitted(self, space: &Space, size: UVec3, extent: Extent, margin: f64) -> Self {
        let half = size.as_dvec3() / 2.0;
        let matrix = space.index_to_world.matrix3;
        let radius = [
            DVec3::new(1.0, 1.0, 1.0),
            DVec3::new(-1.0, 1.0, 1.0),
            DVec3::new(1.0, -1.0, 1.0),
            DVec3::new(1.0, 1.0, -1.0),
        ]
        .map(|corner| (matrix * (half * corner)).length())
        .into_iter()
        .fold(0.0, f64::max);
        let shortest = extent.logical.min_element().max(1.0);
        // In perspective the front of the volume is nearer than its middle, and looks larger.
        let slope = self.perspective().unwrap_or(0.0) * shortest / extent.logical.y.max(1.0);
        let scale = 2.0 * radius / shortest * (1.0 + slope * slope).sqrt() * margin;
        Self {
            center: space.index_to_world.transform_point3(half - 0.5),
            scale: if scale > 0.0 && scale.is_finite() { scale } else { 1.0 },
            ..self
        }
    }

    /// World directions of right, down and forward.
    #[must_use]
    pub fn basis(&self) -> [DVec3; 3] {
        [DVec3::X, DVec3::Y, DVec3::Z].map(|axis| self.orientation * axis)
    }

    /// The rays behind the device pixels.
    #[must_use]
    pub fn rays(&self, space: &Space, extent: Extent) -> RayFrame {
        let to_index: DAffine3 = space.world_to_index();
        let [right, down, forward] = self.basis();
        let per_pixel = self.scale / extent.pixel_ratio;
        let middle = extent.device() / 2.0;
        let corner = self.center - right * (middle.x * per_pixel) - down * (middle.y * per_pixel);
        let du = to_index.transform_vector3(right * per_pixel);
        let dv = to_index.transform_vector3(down * per_pixel);
        match self.perspective() {
            None => RayFrame {
                origin: to_index.transform_point3(corner),
                origin_du: du,
                origin_dv: dv,
                direction: to_index.transform_vector3(forward),
                direction_du: DVec3::ZERO,
                direction_dv: DVec3::ZERO,
            },
            Some(slope) => {
                let distance = middle.y * per_pixel / slope;
                let eye = self.center - forward * distance;
                RayFrame {
                    origin: to_index.transform_point3(eye),
                    origin_du: DVec3::ZERO,
                    origin_dv: DVec3::ZERO,
                    direction: to_index.transform_vector3(corner - eye),
                    direction_du: du,
                    direction_dv: dv,
                }
            }
        }
    }

    /// The device pixel coordinate of a world position and its distance behind the
    /// centre plane. `None` for a position at or behind the eye.
    #[must_use]
    pub fn project(&self, extent: Extent, world: DVec3) -> Option<(DVec2, f64)> {
        let [right, down, forward] = self.basis();
        let d = world - self.center;
        let per_pixel = self.scale / extent.pixel_ratio;
        let middle = extent.device() / 2.0;
        let depth = d.dot(forward);
        let shrink = match self.perspective() {
            None => 1.0,
            Some(slope) => {
                let distance = middle.y * per_pixel / slope;
                if distance + depth <= distance * 1e-6 {
                    return None;
                }
                distance / (distance + depth)
            }
        };
        Some((DVec2::new(d.dot(right), d.dot(down)) * shrink / per_pixel + middle, depth))
    }

    /// Half the picture's height divided by the eye's distance, or `None` for a parallel
    /// view.
    #[must_use]
    pub fn perspective(&self) -> Option<f64> {
        let degrees = self.field_of_view.filter(|fov| (1.0..=120.0).contains(fov))?;
        Some((degrees.to_radians() / 2.0).tan())
    }

    /// Turns the volume as if the pointer had hold of its front.
    pub fn orbit(&mut self, delta: DVec2) {
        let turn = DQuat::from_rotation_y(delta.x * Self::ORBIT_SPEED)
            * DQuat::from_rotation_x(-delta.y * Self::ORBIT_SPEED);
        self.orientation = (self.orientation * turn).normalize();
    }

    /// Moves the picture with the pointer.
    pub fn pan(&mut self, delta: DVec2) {
        let [right, down, _] = self.basis();
        self.center -= (right * delta.x + down * delta.y) * self.scale;
    }

    /// Enlarges by `factor` and keeps the point under `anchor` where it is.
    /// `anchor` is measured from the middle of the viewport.
    pub fn zoom(&mut self, factor: f64, anchor: DVec2) {
        if !(factor.is_finite() && factor > 0.0) {
            return;
        }
        let before = self.scale;
        self.scale = before / factor;
        self.pan(anchor * (1.0 - before / self.scale));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{LevelGeometry, ScreenAxis};
    use proptest::prelude::*;

    /// A slice whose axes are exchanged and mirrored at will.
    fn any_layout(normal: Axis, exchange: bool, right: bool, down: bool) -> Layout {
        let mut layout = Layout::stored(normal);
        if exchange {
            std::mem::swap(&mut layout.right, &mut layout.down);
        }
        layout.right.mirrored = right;
        layout.down.mirrored = down;
        layout
    }

    fn extent(width: f64, height: f64, pixel_ratio: f64) -> Extent {
        Extent { logical: DVec2::new(width, height), pixel_ratio }
    }

    fn close(a: DVec3, b: DVec3) -> bool {
        (a - b).length() < 1e-9 * (1.0 + a.length())
    }

    #[test]
    fn a_fitted_slice_fills_the_viewport() {
        let space = Space::from_spacing(DVec3::new(0.5, 0.5, 2.0), None);
        let size = UVec3::new(200, 100, 10);
        let view = extent(400.0, 400.0, 2.0);
        let layout = Layout::stored(Axis::Z);
        let camera = PlaneCamera::fit(layout, &space, size, view, 1.0);
        let frame = camera.frame(&space, view, 4.0, layout);
        // 200 samples over 800 device pixels, square pixels, centred vertically.
        assert!(close(frame.at(DVec2::new(0.0, 200.0)), DVec3::new(-0.5, -0.5, 4.0)));
        assert!(close(frame.at(DVec2::new(800.0, 600.0)), DVec3::new(199.5, 99.5, 4.0)));
    }

    #[test]
    fn anisotropic_slices_keep_their_physical_shape() {
        // Contract C46: 2 mm rows and 0.5 mm columns.
        let space = Space::from_spacing(DVec3::new(0.5, 2.0, 1.0), None);
        let camera = PlaneCamera { normal: Axis::Z, center: DVec3::splat(256.0), scale: 1.0 };
        let layout = Layout::stored(Axis::Z);
        let frame = camera.frame(&space, extent(100.0, 100.0, 1.0), 0.0, layout);
        assert_eq!((frame.du.x, frame.dv.y), (2.0, 0.5));
    }

    /// Stored rows drawn from the bottom to the top.
    fn upside_down(normal: Axis) -> Layout {
        let mut layout = Layout::stored(normal);
        layout.down.mirrored = true;
        layout
    }

    #[test]
    fn whole_zooms_show_whole_samples_of_a_level() {
        // At 1 sample per pixel level 0 is shown, at 2 the level that averages pairs, and
        // so on. Wherever the picture is moved to, a pixel is one sample of that level.
        let space = Space::default();
        let layout = upside_down(Axis::Z);
        for factor in [1_u32, 2, 3, 8] {
            let level = LevelGeometry::averaged(UVec3::splat(4096), UVec3::splat(factor));
            for center in [10.0, 10.3, 10.5, 77.123] {
                for pixels in [100.0, 101.0] {
                    let scale = f64::from(factor);
                    let camera =
                        PlaneCamera { normal: Axis::Z, center: DVec3::splat(center), scale };
                    let frame = camera.frame(&space, extent(pixels, pixels, 1.0), 0.0, layout);
                    let sample = level.from_base(frame.at(DVec2::splat(0.5)));
                    assert!((sample.x - sample.x.round()).abs() < 1e-9, "{factor} {center}");
                    assert!((sample.y - sample.y.round()).abs() < 1e-9, "{factor} {center}");
                }
            }
        }
    }

    #[test]
    fn enlarged_samples_have_edges_on_pixel_edges() {
        let camera = PlaneCamera { normal: Axis::X, center: DVec3::splat(5.17), scale: 1.0 / 8.0 };
        let view = extent(90.0, 90.0, 1.0);
        let frame = camera.frame(&Space::default(), view, 0.0, Layout::stored(Axis::X));
        let edge = (frame.origin.y + 0.5) * 8.0;
        assert!((edge - edge.round()).abs() < 1e-9);
    }

    #[test]
    fn a_layout_can_exchange_rows_and_columns() {
        // Rows of the picture run along z, columns along x.
        let space = Space::from_spacing(DVec3::new(0.5, 1.0, 2.0), None);
        let layout = Layout {
            normal: Axis::Y,
            right: ScreenAxis { axis: Axis::Z, mirrored: false },
            down: ScreenAxis { axis: Axis::X, mirrored: true },
        };
        let size = UVec3::new(100, 7, 50);
        let view = extent(200.0, 200.0, 1.0);
        let camera = PlaneCamera::fit(layout, &space, size, view, 1.0);
        assert!((camera.scale - 0.5).abs() < 1e-12, "z is 100 units long, x only 50");
        let frame = camera.frame(&space, view, 3.0, layout);
        assert!(close(frame.at(DVec2::new(0.0, 50.0)), DVec3::new(99.5, 3.0, -0.5)));
        assert!(close(frame.at(DVec2::new(200.0, 150.0)), DVec3::new(-0.5, 3.0, 49.5)));
    }

    #[test]
    fn standard_views_never_mirror() {
        for frame in [SpaceFrame::Image, SpaceFrame::Patient] {
            for viewpoint in Viewpoint::ALL {
                let q = VolumeCamera::orientation_for(frame, viewpoint);
                let [right, down, forward] = [DVec3::X, DVec3::Y, DVec3::Z].map(|v| q * v);
                assert!((right.cross(down) - forward).length() < 1e-9, "{frame:?} {viewpoint:?}");
            }
        }
        let front = VolumeCamera::orientation_for(SpaceFrame::Patient, Viewpoint::Front);
        // Facing the patient: the patient's left is on the right, the head is up.
        assert!((front * DVec3::X - DVec3::NEG_X).length() < 1e-9);
        assert!((front * DVec3::Y - DVec3::NEG_Z).length() < 1e-9);
    }

    #[test]
    fn a_camera_knows_its_viewpoint_until_it_is_turned() {
        let view = extent(200.0, 100.0, 1.0);
        for frame in [SpaceFrame::Image, SpaceFrame::Patient] {
            let space = Space { frame, ..Space::default() };
            for viewpoint in Viewpoint::ALL {
                let mut camera =
                    VolumeCamera::fit(&space, UVec3::new(30, 20, 10), view, viewpoint, 1.0);
                assert_eq!(camera.viewpoint(frame), Some(viewpoint));
                camera.pan(DVec2::new(7.0, 3.0));
                camera.zoom(3.0, DVec2::new(5.0, 9.0));
                camera.orientation = -camera.orientation;
                assert_eq!(camera.viewpoint(frame), Some(viewpoint), "it only moved");
                camera.orbit(DVec2::new(0.0, 1.0));
                assert_eq!(camera.viewpoint(frame), None, "{frame:?} {viewpoint:?}");
                camera.orbit(DVec2::new(0.0, -1.0));
                assert_eq!(camera.viewpoint(frame), Some(viewpoint), "it was turned back");
            }
        }
    }

    #[test]
    fn the_front_follows_the_pointer_when_turning() {
        let space = Space::default();
        let view = extent(200.0, 200.0, 1.0);
        let mut camera = VolumeCamera::fit(&space, UVec3::splat(100), view, Viewpoint::Front, 1.0);
        let front = camera.center - camera.basis()[2] * 40.0;
        let (before, _) = camera.project(view, front).unwrap();
        camera.orbit(DVec2::new(10.0, 6.0));
        let (after, _) = camera.project(view, front).unwrap();
        assert!(after.x > before.x + 1.0 && after.y > before.y + 1.0);
    }

    #[test]
    fn the_tilted_view_shows_the_front_the_top_and_a_side() {
        let q = VolumeCamera::orientation_for(SpaceFrame::Image, Viewpoint::Tilted);
        // A face is visible when its outward direction points back at the camera.
        let forward = q * DVec3::Z;
        let faces_camera = |outward: DVec3| outward.dot(forward) < -0.2;
        assert!(faces_camera(DVec3::NEG_Z), "front");
        assert!(faces_camera(DVec3::NEG_Y), "top");
        assert!(faces_camera(DVec3::X), "right");
    }

    #[test]
    fn a_fitted_volume_stays_inside_whatever_the_angle() {
        let space = Space::from_spacing(DVec3::new(1.0, 1.0, 5.0), None);
        let size = UVec3::new(64, 96, 20);
        // The largest distance of a corner from the middle, as a part of the way to the edge.
        let reach = |camera: &VolumeCamera, view: Extent| {
            (0..8_u32)
                .map(|corner| {
                    let pick = |bit: u32, n: u32| {
                        if corner >> bit & 1 == 0 { -0.5 } else { f64::from(n) - 0.5 }
                    };
                    let index = DVec3::new(pick(0, size.x), pick(1, size.y), pick(2, size.z));
                    let world = space.index_to_world.transform_point3(index);
                    let (pixel, _) = camera.project(view, world).unwrap();
                    (pixel / view.device() * 2.0 - 1.0).abs().max_element()
                })
                .fold(0.0, f64::max)
        };
        for view in [extent(300.0, 500.0, 2.0), extent(500.0, 300.0, 1.0)] {
            for field_of_view in [None, Some(30.0), Some(90.0)] {
                let camera = VolumeCamera::fit(&space, size, view, Viewpoint::Tilted, 1.0);
                let mut camera = VolumeCamera { field_of_view, ..camera };
                let mut farthest = 0.0;
                for step in 0..60 {
                    camera.orbit(DVec2::new(31.0, f64::from(step % 7) * 9.0));
                    let fitted = camera.refitted(&space, size, view, 1.0);
                    assert_eq!(fitted.orientation, camera.orientation);
                    assert_eq!(fitted.field_of_view, field_of_view);
                    farthest = reach(&fitted, view).max(farthest);
                }
                assert!((0.8..=1.0 + 1e-9).contains(&farthest), "{field_of_view:?} {farthest}");
            }
        }
    }

    #[test]
    fn perspective_and_parallel_views_agree_on_the_centre_plane() {
        let space = Space::from_spacing(DVec3::new(0.3, 0.3, 1.0), None);
        let view = extent(320.0, 200.0, 1.5);
        let parallel =
            VolumeCamera::fit(&space, UVec3::new(90, 80, 30), view, Viewpoint::Tilted, 1.1);
        let perspective = VolumeCamera { field_of_view: Some(40.0), ..parallel };
        for pixel in [DVec2::ZERO, DVec2::new(100.0, 250.0), view.device()] {
            let (start, _) = parallel.rays(&space, view).at(pixel);
            let (eye, direction) = perspective.rays(&space, view).at(pixel);
            assert!((start - (eye + direction)).length() < 1e-6);
        }
    }

    #[test]
    fn projecting_finds_the_ray_through_a_point() {
        let space = Space::from_spacing(DVec3::new(0.3, 0.3, 1.0), None);
        let view = extent(320.0, 200.0, 1.5);
        let camera =
            VolumeCamera::fit(&space, UVec3::new(90, 80, 30), view, Viewpoint::Tilted, 1.1);
        for field_of_view in [None, Some(50.0)] {
            let camera = VolumeCamera { field_of_view, ..camera };
            let index = DVec3::new(70.0, 13.0, 22.0);
            let world = space.index_to_world.transform_point3(index);
            let (pixel, _) = camera.project(view, world).unwrap();
            let (start, direction) = camera.rays(&space, view).at(pixel);
            let along = (index - start).dot(direction) / direction.length_squared();
            assert!((start + direction * along - index).length() < 1e-6);
        }
        let perspective = VolumeCamera { field_of_view: Some(50.0), ..camera };
        assert_eq!(perspective.project(view, camera.center - camera.basis()[2] * 1e6), None);
        let is_parallel =
            |fov: f64| VolumeCamera { field_of_view: Some(fov), ..camera }.perspective().is_none();
        assert_eq!([0.9, 1.0, 120.0, 121.0].map(is_parallel), [true, false, false, true]);
    }

    proptest! {
        #[test]
        fn zoom_keeps_the_sample_under_the_pointer(
            factor in 0.2_f64..5.0, x in -300.0_f64..300.0, y in -200.0_f64..200.0,
            exchange: bool, right: bool, down: bool, scale in 0.011_f64..9.7,
        ) {
            let space = Space::from_spacing(DVec3::new(0.7, 1.3, 2.0), None);
            let view = extent(640.0, 480.0, 2.0);
            let layout = any_layout(Axis::Y, exchange, right, down);
            let mut camera = PlaneCamera { normal: Axis::Y, center: DVec3::splat(50.0), scale };
            let anchor = DVec2::new(x, y);
            let pixel = (anchor + view.logical / 2.0) * view.pixel_ratio;
            let before = camera.frame(&space, view, 0.0, layout);
            camera.zoom(&space, layout, factor, anchor);
            let after = camera.frame(&space, view, 0.0, layout);
            // Edge alignment may move a frame by up to one pixel.
            let tolerance = before.du.length().max(before.dv.length()).max(1.0) * 1.01
                + after.du.length().max(after.dv.length());
            prop_assert!((before.at(pixel) - after.at(pixel)).length() <= tolerance);
        }

        #[test]
        fn a_pan_moves_the_picture_with_the_pointer(
            dx in -200.0_f64..200.0, dy in -200.0_f64..200.0,
            exchange: bool, right: bool, down: bool,
        ) {
            let space = Space::from_spacing(DVec3::new(0.7, 1.3, 2.0), None);
            let view = extent(640.0, 480.0, 1.0);
            let layout = any_layout(Axis::Z, exchange, right, down);
            let mut camera = PlaneCamera { normal: Axis::Z, center: DVec3::splat(50.0), scale: 0.37 };
            let mark = DVec3::new(44.0, 61.0, 0.0);
            let before = camera.frame(&space, view, 0.0, layout).project(mark);
            camera.pan(&space, layout, DVec2::new(dx, dy));
            let after = camera.frame(&space, view, 0.0, layout).project(mark);
            prop_assert!((after - before - DVec2::new(dx, dy)).length() < 1e-6);
        }

        #[test]
        fn projecting_undoes_the_frame(
            x in 0.0_f64..640.0, y in 0.0_f64..480.0, exchange: bool,
        ) {
            let space = Space::from_spacing(DVec3::new(0.7, 1.3, 2.0), None);
            let camera = PlaneCamera { normal: Axis::X, center: DVec3::splat(9.0), scale: 0.21 };
            let layout = any_layout(Axis::X, exchange, true, false);
            let frame = camera.frame(&space, extent(640.0, 480.0, 1.0), 3.0, layout);
            let pixel = DVec2::new(x, y);
            prop_assert!((frame.project(frame.at(pixel)) - pixel).length() < 1e-6);
        }

        #[test]
        fn volume_zoom_keeps_the_point_under_the_pointer(
            factor in 0.2_f64..5.0, x in -300.0_f64..300.0, y in -200.0_f64..200.0,
        ) {
            let space = Space::default();
            let view = extent(640.0, 480.0, 1.0);
            let mut camera = VolumeCamera::fit(&space, UVec3::splat(64), view, Viewpoint::Tilted, 1.0);
            let anchor = DVec2::new(x, y);
            let pixel = anchor + view.logical / 2.0;
            let (before, _) = camera.rays(&space, view).at(pixel);
            camera.zoom(factor, anchor);
            let (after, _) = camera.rays(&space, view).at(pixel);
            prop_assert!((before - after).length() < 1e-6);
        }
    }
}
