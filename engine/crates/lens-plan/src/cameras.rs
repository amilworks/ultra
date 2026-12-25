//! The cameras, and how gestures move them.
//!
//! There are two. All slices share one: they show the same place at the same zoom wherever they
//! stand on the stage. The volume has its own. Both stay as they are while no viewport shows
//! them.

use lens_core::{
    SourceInfo,
    camera::{Extent, PlaneCamera, Viewpoint, VolumeCamera},
    glam::{DVec2, DVec3},
    view::{Camera, Gesture, Look, Stage, View, Viewport},
};

/// Room around a slice that is shown whole.
const MARGIN: f64 = 1.02;
/// The closest zoom, in logical pixels per sample.
const CLOSEST: f64 = 64.0;
/// The farthest zoom, compared with the one that shows everything.
const FARTHEST: f64 = 4.0;
/// Where a point that was out of sight appears, as a part of the way from the middle of the
/// viewport to its edge.
const REVEALED: f64 = 0.75;

/// What is shown, and where.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Subject<'a> {
    pub(crate) info: &'a SourceInfo,
    /// Fitted to the source by [`View::for_source`].
    pub(crate) view: &'a View,
    pub(crate) stage: &'a Stage,
}

impl<'a> Subject<'a> {
    fn viewports(self, wanted: impl Fn(Look) -> bool) -> impl Iterator<Item = &'a Viewport> {
        self.stage.viewports.iter().filter(move |viewport| wanted(viewport.look))
    }

    fn extent(self, viewport: &Viewport) -> Extent {
        viewport.extent(self.stage.pixel_ratio)
    }
}

/// What one viewport sees through.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Eye {
    pub(crate) camera: Camera,
    /// Whether it shows everything, and follows a change of size.
    pub(crate) fitted: bool,
}

/// The camera of all slices. Which slices they are is not its business.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Slices {
    center: DVec3,
    scale: f64,
    fitted: bool,
}

#[derive(Debug, Default)]
pub(crate) struct Cameras {
    slices: Option<Slices>,
    volume: Option<(VolumeCamera, bool)>,
    /// The point that was made sure to be in sight. An axis that no slice shows keeps the
    /// value from when one did.
    point: DVec3,
}

impl Cameras {
    /// What a viewport sees through. `None` only for one that was never on the stage.
    pub(crate) fn eye(&self, look: Look) -> Option<Eye> {
        if let Some(normal) = look.normal() {
            let Slices { center, scale, fitted } = self.slices?;
            let camera = Camera::Plane(PlaneCamera { normal, center, scale });
            return Some(Eye { camera, fitted });
        }
        self.volume.map(|(camera, fitted)| Eye { camera: Camera::Volume(camera), fitted })
    }

    /// Adapts the cameras to the present stage and view. One that shows everything still does.
    /// If the point has been moved, the other slices follow it as far as they must.
    pub(crate) fn meet(&mut self, subject: Subject<'_>) {
        if self.slices.is_none_or(|slices| slices.fitted) {
            self.slices = whole_slices(subject).or(self.slices);
        }
        if self.volume.is_none_or(|(_, fitted)| fitted) {
            let present = self.volume.map(|(camera, _)| camera);
            self.volume = whole_volume(subject, present).map(|it| (it, true)).or(self.volume);
        }
        self.reveal(subject);
    }

    /// Moves the slices just enough to have the point in sight in all of them, but only along
    /// the axes along which it was moved. Somebody who moved the picture away from the point
    /// wants to see something else.
    fn reveal(&mut self, subject: Subject<'_>) {
        let Subject { info, view, .. } = subject;
        let Some(slices) = &mut self.slices else { return };
        let spacing = info.space.spacing();
        let mut checked = self.point;
        for viewport in subject.viewports(|look| look.normal().is_some()) {
            let Some(normal) = viewport.look.normal() else { continue };
            let size = [viewport.width, viewport.height];
            for (run, pixels) in
                info.space.layout(normal, view.convention).axes().into_iter().zip(size)
            {
                let i = run.axis.index();
                let reach = pixels * slices.scale / spacing[i] / 2.0;
                let away = view.focus[i] - slices.center[i];
                let has_moved = view.focus[i].to_bits() != self.point[i].to_bits();
                if has_moved && !slices.fitted && away.abs() > reach {
                    slices.center[i] = view.focus[i] - away.signum() * reach * REVEALED;
                }
                checked[i] = view.focus[i];
            }
        }
        slices.center = inside(info, slices.center);
        self.point = checked;
    }

    /// Applies a gesture made in a viewport. A camera from outside is taken for any viewport.
    pub(crate) fn gesture(&mut self, subject: Subject<'_>, id: u32, gesture: Gesture) {
        self.meet(subject);
        if let Gesture::Place { camera, fitted } = gesture {
            if is_usable(&camera, subject.info) {
                match camera {
                    Camera::Plane(PlaneCamera { center, scale, .. }) => {
                        self.slices = Some(Slices { center, scale, fitted });
                        // It may show another place than the point on purpose.
                        self.point = subject.view.focus;
                    }
                    Camera::Volume(camera) => self.volume = Some((camera, fitted)),
                }
            }
        } else if let Some(viewport) = subject.stage.viewport(id) {
            match (viewport.look, &mut self.slices, &mut self.volume) {
                (Look::Volume, _, Some((camera, fitted))) => {
                    turn(subject, viewport, gesture, camera, fitted);
                }
                (Look::X | Look::Y | Look::Z, Some(slices), _) => {
                    slices.moved(subject, viewport, gesture);
                }
                _ => {}
            }
        }
        // One that shows everything from now on is made for the present stage.
        self.meet(subject);
    }
}

impl Slices {
    fn moved(&mut self, subject: Subject<'_>, viewport: &Viewport, gesture: Gesture) {
        let Subject { info, view, .. } = subject;
        let Some(normal) = viewport.look.normal() else { return };
        let layout = info.space.layout(normal, view.convention);
        let mut camera = PlaneCamera { normal, center: self.center, scale: self.scale };
        match gesture {
            Gesture::Fit => {
                self.fitted = true;
                return;
            }
            Gesture::Pan { dx, dy } => camera.pan(&info.space, layout, DVec2::new(dx, dy)),
            Gesture::Zoom { factor, x, y } => {
                let whole = whole_slices(subject).map_or(self.scale, |whole| whole.scale);
                let factor = zoomed(info, self.scale, whole, factor);
                let anchor = viewport.from_middle(DVec2::new(x, y));
                camera.zoom(&info.space, layout, factor, anchor);
                // Along the line of sight, where the pointer has no place, the slices across it
                // are enlarged around the point.
                let i = normal.index();
                let shrink = camera.scale / self.scale;
                camera.center[i] = view.focus[i] + (self.center[i] - view.focus[i]) * shrink;
            }
            Gesture::Orbit { .. }
            | Gesture::Look { .. }
            | Gesture::Perspective { .. }
            | Gesture::Place { .. } => return,
        }
        // Some of the picture always stays in sight.
        *self = Self { center: inside(info, camera.center), scale: camera.scale, fitted: false };
    }
}

/// Moves the camera of the volume. Whoever turns it still sees everything, if that was so
/// before.
fn turn(
    subject: Subject<'_>,
    viewport: &Viewport,
    gesture: Gesture,
    camera: &mut VolumeCamera,
    fitted: &mut bool,
) {
    let Subject { info, .. } = subject;
    match gesture {
        Gesture::Fit => *fitted = true,
        Gesture::Orbit { dx, dy } => camera.orbit(DVec2::new(dx, dy)),
        Gesture::Look { from } => {
            camera.orientation = VolumeCamera::orientation_for(info.space.frame, from);
        }
        Gesture::Perspective { field_of_view } => {
            camera.field_of_view = field_of_view;
            camera.field_of_view = camera.perspective().and(field_of_view);
        }
        Gesture::Pan { dx, dy } => {
            camera.pan(DVec2::new(dx, dy));
            *fitted = false;
        }
        Gesture::Zoom { factor, x, y } => {
            let whole = whole_volume(subject, Some(*camera)).map_or(camera.scale, |it| it.scale);
            let factor = zoomed(info, camera.scale, whole, factor);
            camera.zoom(factor, viewport.from_middle(DVec2::new(x, y)));
            *fitted = false;
        }
        Gesture::Place { .. } => {}
    }
}

/// By how much a picture may be enlarged when `factor` is asked for. `scale` is the present one
/// and `whole` the one that shows everything.
fn zoomed(info: &SourceInfo, scale: f64, whole: f64, factor: f64) -> f64 {
    let closest = (info.space.finest_spacing() / CLOSEST).min(whole);
    // Written so that a factor which is not a number changes nothing.
    let factor = if factor > 0.0 { factor.clamp(1e-3, 1e3) } else { 1.0 };
    scale / (scale / factor).clamp(closest, whole * FARTHEST)
}

/// The place in the data nearest to a point.
fn inside(info: &SourceInfo, point: DVec3) -> DVec3 {
    point.clamp(DVec3::splat(-0.5), info.size().as_dvec3() - 0.5)
}

/// Whether a camera from outside can show anything. It may be nearer or farther than gestures
/// get, but not so much that a GPU could not calculate with it.
fn is_usable(camera: &Camera, info: &SourceInfo) -> bool {
    let place_is_known = match camera {
        Camera::Plane(camera) => camera.center.is_finite(),
        Camera::Volume(camera) => camera.center.is_finite() && camera.orientation.is_normalized(),
    };
    let samples_per_pixel = scale_of(camera) / info.space.finest_spacing();
    place_is_known && (1e-6..=1e6).contains(&samples_per_pixel)
}

/// World units per logical pixel.
pub(crate) fn scale_of(camera: &Camera) -> f64 {
    match camera {
        Camera::Plane(camera) => camera.scale,
        Camera::Volume(camera) => camera.scale,
    }
}

/// The zoom at which every slice on the stage is shown whole. `None` without slices.
fn whole_slices(subject: Subject<'_>) -> Option<Slices> {
    let Subject { info, view, .. } = subject;
    let fit = |viewport: &Viewport| {
        let layout = info.space.layout(viewport.look.normal()?, view.convention);
        let extent = subject.extent(viewport);
        Some(PlaneCamera::fit(layout, &info.space, info.size(), extent, MARGIN))
    };
    let widest = |a: PlaneCamera, b: PlaneCamera| if b.scale > a.scale { b } else { a };
    let PlaneCamera { center, scale, .. } =
        subject.viewports(|look| look.normal().is_some()).filter_map(fit).reduce(widest)?;
    Some(Slices { center, scale, fitted: true })
}

/// The present camera of the volume, or a new one, with which every viewport shows all of it.
/// `None` without a viewport for it.
fn whole_volume(subject: Subject<'_>, present: Option<VolumeCamera>) -> Option<VolumeCamera> {
    let (space, size) = (&subject.info.space, subject.info.size());
    let fit = |viewport: &Viewport| match (present, subject.extent(viewport)) {
        (Some(camera), extent) => camera.refitted(space, size, extent, 1.0),
        (None, extent) => VolumeCamera::fit(space, size, extent, Viewpoint::Tilted, 1.0),
    };
    let widest = |a: VolumeCamera, b: VolumeCamera| if b.scale > a.scale { b } else { a };
    subject.viewports(|look| look == Look::Volume).map(fit).reduce(widest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{look_at, source, stage};
    use lens_core::glam::UVec3;

    struct Setup {
        info: SourceInfo,
        view: View,
        stage: Stage,
        cameras: Cameras,
    }

    impl Setup {
        fn new(looks: &[Look]) -> Self {
            let info = source(UVec3::new(512, 384, 48), &[UVec3::ONE]);
            let (view, stage) = look_at(&info, looks);
            let mut setup = Self { info, view, stage, cameras: Cameras::default() };
            setup.meet();
            setup
        }

        fn meet(&mut self) {
            let subject = Subject { info: &self.info, view: &self.view, stage: &self.stage };
            self.cameras.meet(subject);
        }

        fn gesture(&mut self, id: u32, gesture: Gesture) {
            let subject = Subject { info: &self.info, view: &self.view, stage: &self.stage };
            self.cameras.gesture(subject, id, gesture);
        }

        fn show(&mut self, looks: &[Look]) {
            self.stage = stage(looks);
            self.meet();
        }

        fn eye(&self, look: Look) -> Eye {
            self.cameras.eye(look).unwrap()
        }

        fn scale(&self, look: Look) -> f64 {
            scale_of(&self.eye(look).camera)
        }

        fn center(&self) -> DVec3 {
            self.cameras.slices.unwrap().center
        }

        fn volume(&self) -> VolumeCamera {
            self.cameras.volume.unwrap().0
        }

        /// Where the point is in a viewport, from -1 at the left and upper edge to 1.
        fn point(&self, id: u32) -> DVec2 {
            let viewport = self.stage.viewport(id).unwrap();
            let Camera::Plane(camera) = self.eye(viewport.look).camera else { panic!() };
            let extent = viewport.extent(self.stage.pixel_ratio);
            let layout = self.info.space.layout(camera.normal, self.view.convention);
            let frame = camera.frame(&self.info.space, extent, 0.0, layout);
            frame.project(self.view.focus) / extent.device() * 2.0 - 1.0
        }
    }

    const fn zoom(factor: f64, x: f64, y: f64) -> Gesture {
        Gesture::Zoom { factor, x, y }
    }

    #[test]
    fn cameras_follow_the_size_until_they_are_moved() {
        let mut setup = Setup::new(&[Look::Z]);
        let fitted = setup.scale(Look::Z);
        setup.stage.viewports[0].width /= 2.0;
        setup.meet();
        assert!((setup.scale(Look::Z) - fitted * 2.0).abs() < 1e-9);
        setup.gesture(0, zoom(2.0, 10.0, 10.0));
        let moved = setup.scale(Look::Z);
        assert!((moved - fitted).abs() < 1e-9);
        setup.stage.viewports[0].width *= 2.0;
        setup.meet();
        assert!((setup.scale(Look::Z) - moved).abs() < 1e-12);
        setup.gesture(0, Gesture::Pan { dx: 9.0, dy: 0.0 });
        assert!(!setup.eye(Look::Z).fitted);
        setup.gesture(0, Gesture::Fit);
        assert!(setup.eye(Look::Z).fitted);
        assert!((setup.scale(Look::Z) - fitted).abs() < 1e-9);
    }

    #[test]
    fn slices_share_zoom_and_place_and_nothing_is_lost_while_they_are_away() {
        let mut setup = Setup::new(&[Look::Z]);
        setup.gesture(0, zoom(4.0, 100.0, 100.0));
        let (scale, center) = (setup.scale(Look::Z), setup.center());
        setup.show(&[Look::Z, Look::Y, Look::X, Look::Volume]);
        for look in [Look::X, Look::Y, Look::Z] {
            assert_eq!(setup.scale(look), scale);
        }
        assert_eq!(setup.center(), center);
        setup.gesture(3, Gesture::Orbit { dx: 40.0, dy: 9.0 });
        let orientation = setup.volume().orientation;
        // Nothing at all, then only the volume, then a slice.
        setup.show(&[]);
        setup.show(&[Look::Volume]);
        assert_eq!(setup.volume().orientation, orientation);
        setup.show(&[Look::Y]);
        assert_eq!((setup.scale(Look::Y), setup.center()), (scale, center));
    }

    #[test]
    fn the_smallest_viewport_decides_what_everything_means() {
        let mut setup = Setup::new(&[Look::Z, Look::Y, Look::Volume, Look::Volume]);
        let before = [Look::Z, Look::Volume].map(|look| setup.scale(look));
        setup.stage.viewports[0].width /= 4.0;
        setup.stage.viewports[3].width /= 4.0;
        setup.meet();
        for (look, before) in [Look::Z, Look::Volume].into_iter().zip(before) {
            assert!(setup.scale(look) > before * 2.0);
        }
        assert_eq!(setup.scale(Look::Y), setup.scale(Look::Z));
    }

    #[test]
    fn other_slices_are_enlarged_around_the_point() {
        let mut setup = Setup::new(&[Look::Z, Look::Y, Look::X]);
        setup.view.focus = DVec3::new(100.0, 90.0, 3.0);
        setup.meet();
        let before = [1, 2].map(|id| setup.point(id).y);
        // The point is under the pointer.
        let at = (setup.point(0) + 1.0) / 2.0 * DVec2::new(400.0, 300.0);
        setup.gesture(0, zoom(8.0, at.x, at.y));
        for (id, before) in [1, 2].into_iter().zip(before) {
            assert!((setup.point(id).y - before).abs() < 1e-6, "it stays where it was");
        }
        // The same as if the others had been there.
        let center = setup.center();
        let mut alone = Setup::new(&[Look::Z]);
        alone.view.focus = setup.view.focus;
        alone.gesture(0, zoom(8.0, at.x, at.y));
        assert!((alone.center() - center).abs().max_element() < 1e-6);
    }

    #[test]
    fn a_slice_moves_only_if_the_point_would_be_out_of_sight() {
        let mut setup = Setup::new(&[Look::Z, Look::Y, Look::X]);
        setup.view.focus = DVec3::new(255.0, 191.0, 24.0);
        setup.gesture(0, zoom(8.0, 200.0, 150.0));
        let center = setup.center();
        // 400 × 300 pixels show 65 × 49 samples here.
        setup.view.focus += DVec3::new(20.0, -10.0, 9.0);
        setup.meet();
        assert_eq!(setup.center(), center, "still in sight");
        setup.view.focus.x += 60.0;
        setup.meet();
        assert!((setup.point(0).x - REVEALED).abs() < 1e-3 && setup.point(0).y.abs() < 1.0);
        assert_eq!((setup.center().y, setup.center().z), (center.y, center.z));
        // Whoever moves the picture away from the point wants to see something else, also while
        // the point goes from slice to slice.
        setup.gesture(0, Gesture::Pan { dx: 900.0, dy: 0.0 });
        let center = setup.center();
        assert!(setup.point(0).x > 1.0);
        setup.view.focus.z -= 3.0;
        setup.meet();
        assert_eq!(setup.center(), center);
    }

    #[test]
    fn a_point_that_was_moved_unseen_is_in_sight_when_its_slices_come() {
        let mut setup = Setup::new(&[Look::Z]);
        setup.info.levels[0].geometry.size.z = 400;
        setup.view.focus.z = 20.0;
        setup.gesture(0, zoom(8.0, 200.0, 150.0));
        setup.view.focus.z = 380.0;
        setup.meet();
        setup.show(&[Look::Z, Look::Y, Look::X]);
        for id in 0..3 {
            assert!(setup.point(id).abs().max_element() < 1.0, "{id}");
        }
    }

    #[test]
    fn zoom_has_limits_and_nonsense_changes_nothing() {
        let mut setup = Setup::new(&[Look::Z, Look::Volume]);
        for (id, look) in [(0, Look::Z), (1, Look::Volume)] {
            let whole = setup.scale(look);
            let mut zoom = |factor| {
                setup.gesture(id, zoom(factor, 0.0, 0.0));
                setup.scale(look)
            };
            assert_eq!(zoom(f64::NAN), whole);
            assert_eq!(zoom(-2.0), whole);
            assert!((0..9).map(|_| zoom(0.1)).all(|scale| scale <= whole * 4.0 + 1e-9));
            assert!((0..9).map(|_| zoom(1e9)).all(|scale| scale >= 1.0 / 64.0 - 1e-9));
        }
    }

    #[test]
    fn whoever_turns_a_volume_still_sees_all_of_it_and_fit_keeps_the_angle() {
        let mut setup = Setup::new(&[Look::Volume]);
        setup.gesture(0, Gesture::Look { from: Viewpoint::Side });
        setup.gesture(0, Gesture::Orbit { dx: 30.0, dy: 20.0 });
        setup.gesture(0, Gesture::Perspective { field_of_view: Some(30.0) });
        let Eye { camera: Camera::Volume(turned), fitted: true } = setup.eye(Look::Volume) else {
            panic!("not everything is in sight")
        };
        setup.stage.viewports[0].width /= 4.0;
        setup.meet();
        assert!(setup.scale(Look::Volume) > turned.scale * 2.0);
        setup.gesture(0, zoom(3.0, 0.0, 0.0));
        assert!(!setup.eye(Look::Volume).fitted);
        setup.gesture(0, Gesture::Fit);
        assert!(setup.eye(Look::Volume).fitted);
        let fitted = setup.volume();
        assert_eq!((fitted.orientation, fitted.field_of_view), (turned.orientation, Some(30.0)));
        for nonsense in [None, Some(f64::NAN), Some(0.0), Some(500.0)] {
            setup.gesture(0, Gesture::Perspective { field_of_view: nonsense });
            assert_eq!(setup.volume().field_of_view, None);
        }
    }

    #[test]
    fn a_camera_from_outside_is_taken_if_it_can_show_anything() {
        let mut setup = Setup::new(&[Look::Z, Look::Volume]);
        setup.gesture(0, zoom(6.0, 30.0, 40.0));
        setup.gesture(0, Gesture::Pan { dx: 900.0, dy: 0.0 });
        setup.gesture(1, Gesture::Orbit { dx: 30.0, dy: 40.0 });
        let eyes = [Look::Z, Look::Volume].map(|look| setup.eye(look));
        // A new engine for the same file, before it has any viewports.
        let mut again = Setup { cameras: Cameras::default(), stage: stage(&[]), ..setup };
        for Eye { camera, fitted } in eyes {
            again.gesture(9, Gesture::Place { camera, fitted });
        }
        again.show(&[Look::Z, Look::Volume]);
        assert_eq!([Look::Z, Look::Volume].map(|look| again.eye(look)), eyes);
        for scale in [f64::NAN, 0.0, 1e-200, 1e200, -1.0] {
            let camera = Camera::Volume(VolumeCamera { scale, ..again.volume() });
            again.gesture(1, Gesture::Place { camera, fitted: false });
            assert_eq!(again.eye(Look::Volume), eyes[1], "{scale}");
        }
    }
}
