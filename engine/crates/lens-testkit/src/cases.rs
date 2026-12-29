//! Scenes that two renderers draw and compare.
//!
//! Together they cover the rules of `docs/picture.md` for one viewport and one level whose samples
//! are all there. The fast renderer is compared with the reference on each of them, in native tests
//! and in a self-check inside browsers. What they do not cover:
//!
//! - what is decided before a picture is drawn: the level, the automatic window, which samples of a
//!   file are missing, and how coarser levels are written;
//! - data that is not there, and a lack of memory;
//! - what no picture shows within the tolerance, like the choice between two channels that are
//!   almost equally bright. For this there are the unit tests of `lens-cpu`.
//!
//! No scene lets a rounding error decide, because two correct renderers would then disagree.
//! So most windows begin and end at odd places, and no large flat area has exactly the
//! brightness of a surface. The example `gallery` checks this: it moves every scene by about
//! the rounding error of an `f32` and measures how much changes.

mod patterns;
mod slices;
mod volumes;

use lens_core::{
    Axis, Level, Window,
    camera::{Extent, PlaneCamera, VolumeCamera},
    glam::{DQuat, DVec3, UVec2},
    num,
    picture::Picture,
    view::{Camera, Look, Stage, View, VolumeMode},
};
use lens_cpu::Shot;

use crate::{BACKGROUND, PENDING, Phantom, Tolerance, stage, view, viewport};

/// A scene.
///
/// Which level is drawn is not part of it. Whoever compares takes the level that the fast
/// renderer has used, or each of them.
#[derive(Clone, Debug)]
pub struct Case {
    /// What it shows. Unique, and usable as a file name.
    pub name: &'static str,
    /// The data.
    pub phantom: Phantom,
    /// How it is shown.
    pub view: View,
    /// What the viewport looks at.
    pub look: Look,
    /// From where. `None` would be the fitted camera, but no text says how much room it
    /// leaves around the data. So every case names its camera.
    pub camera: Option<Camera>,
    /// The canvas in device pixels.
    pub size: UVec2,
    /// Device pixels per logical pixel.
    pub pixel_ratio: f64,
    /// How much a correct picture may differ from the expected one.
    pub tolerance: Tolerance,
}

impl Case {
    /// One viewport that fills the canvas.
    #[must_use]
    pub fn stage(&self) -> Stage {
        let viewport = viewport(self.look, self.size, self.pixel_ratio);
        let stage = stage(self.size.x, self.size.y, vec![viewport]);
        Stage { pixel_ratio: self.pixel_ratio, ..stage }
    }

    /// The level that is shown if there is memory enough: "Level" in `docs/picture.md`.
    ///
    /// # Panics
    /// When the case names no camera.
    #[must_use]
    pub fn level(&self) -> u32 {
        let info = &self.phantom.info;
        let width = |level: &Level| level.geometry.scale * info.space.spacing();
        let coarsest = |fits: &dyn Fn(&Level) -> bool| info.levels.iter().rposition(fits);
        // At whole zooms a sample is a pixel wide up to rounding errors.
        let pixel = |scale: f64| scale / self.pixel_ratio * (1.0 + 1e-6);
        let level = match self.camera.expect("a case names its camera") {
            Camera::Volume(camera) => {
                coarsest(&|level| width(level).max_element() <= pixel(camera.scale))
            }
            Camera::Plane(PlaneCamera { normal, scale, .. }) => {
                let pixel = pixel(scale);
                let finest = info.space.spacing();
                let along = normal.others().map(Axis::index);
                let focus = f64::from(num::nearest_sample(self.view.focus[normal.index()]));
                let is_fine = |level: &Level| {
                    level.geometry.sample_at(normal, focus).is_some()
                        && along.iter().all(|&i| width(level)[i] <= pixel.max(finest[i]))
                };
                let keeps_slices = |level: &Level| level.geometry.scale[normal.index()] <= 1.0;
                let is_close =
                    |level: &Level| along.iter().all(|&i| pixel <= 4.0 * width(level)[i]);
                let is_good =
                    |level: &Level| is_fine(level) && keeps_slices(level) && is_close(level);
                let compares = self.view.channels.iter().any(|channel| {
                    let scale = info.channels[channel.channel as usize].scale;
                    channel.tone(scale).is_some_and(|tone| tone.window.is_threshold())
                });
                let best = if compares {
                    info.levels.iter().position(is_good)
                } else {
                    coarsest(&is_good)
                };
                best.or_else(|| coarsest(&is_fine))
            }
        };
        u32::try_from(level.unwrap_or(0)).unwrap()
    }

    /// The picture that the reference renderer makes of a level.
    ///
    /// # Panics
    /// When the case names no camera.
    #[must_use]
    pub fn expected(&self, level: u32) -> Picture {
        let logical = self.size.as_dvec2() / self.pixel_ratio;
        Shot {
            info: &self.phantom.info,
            samples: &self.phantom,
            view: &self.view,
            camera: self.camera.as_ref().expect("a case names its camera"),
            extent: Extent { logical, pixel_ratio: self.pixel_ratio },
            level,
            background: BACKGROUND,
            pending: PENDING,
        }
        .render()
    }

    /// A slice on 96 × 72 pixels. `center` is the base sample in the middle, and also says
    /// which slice it is. `scale` is the width of a pixel in the world.
    fn slice(
        name: &'static str,
        phantom: Phantom,
        window: [f64; 2],
        normal: Axis,
        center: [f64; 3],
        scale: f64,
    ) -> Self {
        let center = DVec3::from(center);
        let look = match normal {
            Axis::X => Look::X,
            Axis::Y => Look::Y,
            Axis::Z => Look::Z,
        };
        Self {
            name,
            view: View { focus: normal.unit() * center, ..plain(&phantom, window) },
            phantom,
            look,
            camera: Some(Camera::Plane(PlaneCamera { normal, center, scale })),
            size: UVec2::new(96, 72),
            pixel_ratio: 1.0,
            tolerance: Tolerance::SLICE,
        }
    }

    /// A volume on 72 × 64 pixels with its middle in the middle. It is seen along z, after
    /// the viewer has walked around it by the first angle and climbed by the second.
    /// `scale` is the width of a pixel in the world.
    fn volume(
        name: &'static str,
        phantom: Phantom,
        window: [f64; 2],
        mode: VolumeMode,
        [around, up]: [f64; 2],
        scale: f64,
    ) -> Self {
        let mut view = plain(&phantom, window);
        view.volume.mode = mode;
        let middle = (phantom.info.size().as_dvec3() - 1.0) / 2.0;
        let camera = VolumeCamera {
            orientation: DQuat::from_rotation_y(around) * DQuat::from_rotation_x(up),
            center: phantom.info.space.index_to_world.transform_point3(middle),
            scale,
            field_of_view: None,
        };
        Self {
            name,
            phantom,
            view,
            look: Look::Volume,
            camera: Some(Camera::Volume(camera)),
            size: UVec2::new(72, 64),
            pixel_ratio: 1.0,
            tolerance: match mode {
                VolumeMode::Maximum | VolumeMode::Mean => Tolerance::PROJECTION,
                VolumeMode::Composite | VolumeMode::Surface => Tolerance::SHADED,
            },
        }
    }

    /// The same with other settings.
    fn with(mut self, change: impl FnOnce(&mut View)) -> Self {
        change(&mut self.view);
        self
    }

    /// The same volume from elsewhere.
    fn seen(mut self, change: impl FnOnce(&mut VolumeCamera)) -> Self {
        if let Some(Camera::Volume(camera)) = &mut self.camera {
            change(camera);
        }
        self
    }

    /// The same on a canvas of this size in device pixels.
    fn on(mut self, width: u32, height: u32, pixel_ratio: f64) -> Self {
        self.size = UVec2::new(width, height);
        self.pixel_ratio = pixel_ratio;
        self
    }

    /// The same with another tolerance.
    fn within(mut self, tolerance: Tolerance) -> Self {
        self.tolerance = tolerance;
        self
    }
}

fn plain(phantom: &Phantom, [low, high]: [f64; 2]) -> View {
    view(&phantom.info, Window { low, high })
}

/// All scenes. Their samples take about 170 MB of memory.
#[must_use]
pub fn cases() -> Vec<Case> {
    let mut list = slices::cases();
    list.extend(volumes::cases());
    list
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{BTreeSet, HashSet},
        fmt::Debug,
        sync::LazyLock,
        thread,
    };

    use lens_core::{
        Semantics, SpaceFrame,
        color::{MARKS, Rgb},
        view::Interpolation,
    };

    use super::*;

    static CASES: LazyLock<Vec<Case>> = LazyLock::new(cases);

    /// How many slices a case shows. Of a volume it is none.
    fn slices_of(case: &Case) -> u32 {
        case.look.normal().map_or(0, |normal| case.view.slab.slices[normal.index()])
    }

    #[test]
    fn scenes_are_small_and_have_names_of_their_own() {
        assert!((80..=150).contains(&CASES.len()), "{} scenes", CASES.len());
        let names: HashSet<_> = CASES.iter().map(|case| case.name).collect();
        assert_eq!(names.len(), CASES.len());
        for Case { name, size, .. } in &*CASES {
            let is_file_name = |c| matches!(c, 'a'..='z' | '0'..='9' | '-' | '.');
            assert!(name.chars().all(is_file_name), "{name}");
            assert!(size.min_element() >= 64 && size.max_element() <= 128, "{name}: {size}");
        }
    }

    /// Otherwise a renderer without marks would pass.
    #[test]
    fn scenes_with_marks_show_both() {
        let marked: Vec<&Case> =
            CASES.iter().filter(|case| case.name.starts_with("marks-")).collect();
        assert_eq!(marked.len(), 5);
        for case in marked {
            let picture = case.expected(case.level());
            for Rgb(mark) in MARKS {
                let pixels = picture.pixels().iter().filter(|pixel| pixel[..3] == mark).count();
                assert!(pixels > 20, "{}: {pixels} pixels of {mark:?}", case.name);
            }
        }
    }

    /// Otherwise a renderer that compares averages would pass.
    #[test]
    fn scenes_with_thresholds_show_parts() {
        let scenes: Vec<&Case> =
            CASES.iter().filter(|case| case.name.starts_with("threshold-")).collect();
        assert_eq!(scenes.len(), 5);
        for case in scenes {
            let picture = case.expected(case.level());
            let parts = picture.pixels().iter().filter(|pixel| (1..255).contains(&pixel[0]));
            assert!(parts.count() > 500, "{}", case.name);
        }
    }

    #[test]
    fn scenes_ask_for_nothing_that_their_data_does_not_have() {
        for case in &*CASES {
            let Case { name, phantom, view, look, camera, size, .. } = case;
            assert_eq!(phantom.info.validate(), Ok(()), "{name}");
            assert_eq!(view.for_source(&phantom.info).1, Vec::new(), "{name}");
            let suits = match camera.unwrap() {
                Camera::Plane(camera) => look.normal() == Some(camera.normal),
                Camera::Volume(_) => *look == Look::Volume,
            };
            assert!(suits, "{name}");
            let stage = case.stage();
            let [viewport] = stage.viewports[..] else { panic!("{name}") };
            assert_eq!(viewport.extent(stage.pixel_ratio).device(), size.as_dvec2(), "{name}");
        }
    }

    #[test]
    fn every_scene_shows_something() {
        thread::scope(|scope| {
            for some in CASES.chunks(10) {
                scope.spawn(move || some.iter().for_each(shows_something));
            }
        });
    }

    fn shows_something(case: &Case) {
        // The coarsest level is drawn in the shortest time.
        let coarsest = u32::try_from(case.phantom.info.levels.len() - 1).unwrap();
        let picture = case.expected(coarsest);
        let pixels = picture.pixels();
        let colors: HashSet<_> = pixels.iter().collect();
        assert!(colors.len() > 1, "{} has one colour", case.name);
        let is_data =
            |pixel: &&[u8; 4]| ![BACKGROUND.0, PENDING.0].iter().any(|c| pixel[..3] == *c);
        let on_data = pixels.iter().filter(is_data).count();
        assert!(on_data * 20 > pixels.len(), "{}: {on_data} pixels show data", case.name);
    }

    #[test]
    fn every_choice_occurs() {
        let which = |is: &dyn Fn(&Case) -> bool| -> Vec<&Case> {
            CASES.iter().filter(|case| is(case)).collect()
        };
        let slices = which(&|case| case.look != Look::Volume);
        let volumes = which(&|case| case.look == Look::Volume);
        for list in [&slices, &volumes] {
            assert_eq!(values(list, |case| case.phantom.info.voxel), "F32 I16 U16 U32 U8");
            assert_eq!(values(list, |case| case.phantom.info.semantics), "Intensity Labels Rgb");
            let made = values(list, |case| case.phantom.info.levels.last().unwrap().reduction);
            assert_eq!(made, "Mean Mode None Sample");
            assert_eq!(values(list, |case| case.view.mixing), "Add Maximum");
        }

        assert_eq!(values(&slices, |case| case.view.interpolation), "Linear Nearest");
        assert_eq!(values(&slices, |case| case.look), "X Y Z");
        assert_eq!(values(&slices, |case| case.view.channels.len()), "1 2 3 4 8");
        let slabs = which(&|case| slices_of(case) > 1);
        assert_eq!(values(&slabs, |case| case.view.slab.projection), "Maximum Mean Minimum");
        let patients = which(&|case| case.phantom.info.space.frame == SpaceFrame::Patient);
        let conventions = values(&patients, |case| case.view.convention);
        assert_eq!(conventions, "AsStored Neurological Radiological");

        for mode in
            [VolumeMode::Maximum, VolumeMode::Mean, VolumeMode::Composite, VolumeMode::Surface]
        {
            let list = which(&|case| {
                let is_measured = case.phantom.info.semantics == Semantics::Intensity;
                case.look == Look::Volume && case.view.volume.mode == mode && is_measured
            });
            let read = values(&list, |case| case.view.volume.interpolation);
            assert_eq!(read, "Linear Nearest", "{mode:?}");
            let is_perspective = |case: &Case| match case.camera.unwrap() {
                Camera::Volume(camera) => camera.field_of_view.is_some(),
                Camera::Plane(_) => false,
            };
            assert_eq!(values(&list, is_perspective), "false true", "{mode:?} in perspective");
            let levels = values(&list, |case| case.phantom.info.levels.len() > 1);
            assert_eq!(levels, "false true", "{mode:?} of coarser levels");
        }
    }

    /// Rules that are easily right one by one, and wrong where they meet.
    #[test]
    fn rules_that_meet_occur_together() {
        type Shows<'a> = &'a dyn Fn(&Case) -> bool;
        let intensity = |case: &Case| case.phantom.info.semantics == Semantics::Intensity;
        let labels = |case: &Case| case.phantom.info.semantics == Semantics::Labels;
        let volume = |case: &Case| case.look == Look::Volume;
        let colour = |case: &Case| volume(case) && case.phantom.info.semantics == Semantics::Rgb;
        let mode = |case: &Case| case.view.volume.mode;
        let composite =
            |case: &Case| volume(case) && intensity(case) && mode(case) == VolumeMode::Composite;
        let nearest = |case: &Case| case.view.volume.interpolation == Interpolation::Nearest;
        // An eye in the data can be behind the cut.
        let from_outside = |case: &Case| {
            let Some(Camera::Volume(camera)) = case.camera else { return false };
            let Some(angle) = camera.field_of_view else { return false };
            let info = &case.phantom.info;
            let half = f64::from(case.size.y) / case.pixel_ratio * camera.scale / 2.0;
            let radius = (info.size().as_dvec3() * info.space.spacing()).length() / 2.0;
            half / (angle / 2.0).to_radians().tan() > radius
        };
        // Base samples per sample of the level that is drawn.
        let factor = |case: &Case| case.phantom.info.levels[case.level() as usize].geometry.scale;
        let is_uneven = |lengths: DVec3| lengths.max_element() > 1.8 * lengths.min_element();
        let thick_slices = |case: &Case| is_uneven(case.phantom.info.space.spacing());
        // How many samples of the level a pixel covers along x, y and z.
        let covered = |case: &Case, scale: f64| {
            scale / case.pixel_ratio / (factor(case) * case.phantom.info.space.spacing())
        };
        let mirrored_average = |case: &Case| {
            let Some(Camera::Plane(camera)) = case.camera else { return false };
            let layout = case.phantom.info.space.layout(camera.normal, case.view.convention);
            let samples = covered(case, camera.scale);
            layout.axes().iter().all(|run| run.mirrored && samples[run.axis.index()] > 1.01)
        };
        let several_rays = |case: &Case| {
            let Some(Camera::Volume(camera)) = case.camera else { return false };
            covered(case, camera.scale).max_element() > 1.1
        };
        let has_faces = |case: &Case| {
            let style = case.view.volume;
            let is_cut = style.clip.iter().any(|[from, to]| *from > 0.1 || *to < 0.9);
            mode(case) == VolumeMode::Composite && style.cut_faces && is_cut
        };
        let cut = |case: &Case| composite(case) && has_faces(case);
        let backwards = |case: &Case| {
            let mut windows = case.view.channels.iter().filter_map(|channel| channel.window);
            windows.any(|window| window.low > window.high)
        };
        // The slices of a level can cover several of level 0.
        let has_coarse_slices = |case: &Case| {
            case.look.normal().is_some_and(|normal| factor(case)[normal.index()] > 1.0)
        };
        let pairs: [(&str, Shows<'_>); 27] = [
            ("averages in a mirrored slice", &mirrored_average),
            ("a slice across x of an uneven level", &|c| c.look == Look::X && is_uneven(factor(c))),
            ("a slice across y of an uneven level", &|c| c.look == Look::Y && is_uneven(factor(c))),
            ("a slab along y of an uneven level", &|c| {
                c.look == Look::Y && slices_of(c) > 1 && is_uneven(factor(c))
            }),
            ("one coarse slice", &|c| has_coarse_slices(c) && slices_of(c) == 1),
            ("a slab of coarse slices", &|c| has_coarse_slices(c) && slices_of(c) > 1),
            ("labels with a slab", &|c| labels(c) && !volume(c) && slices_of(c) > 1),
            ("gamma in a window that runs backwards", &|c| {
                backwards(c) && c.view.channels[0].gamma > 1.5
            }),
            ("a maximum in a window that runs backwards", &|c| volume(c) && backwards(c)),
            ("a volume of an uneven level", &|c| volume(c) && is_uneven(factor(c))),
            ("a maximum of thick slices", &|c| {
                volume(c) && thick_slices(c) && mode(c) == VolumeMode::Maximum
            }),
            ("a mean of thick slices", &|c| thick_slices(c) && mode(c) == VolumeMode::Mean),
            ("matter in thick slices", &|c| composite(c) && thick_slices(c)),
            ("a surface in thick slices", &|c| thick_slices(c) && mode(c) == VolumeMode::Surface),
            ("labels in thick slices", &|c| volume(c) && labels(c) && thick_slices(c)),
            ("labels in a volume whose first channel is hidden", &|c| {
                volume(c) && labels(c) && c.view.channels[0].channel > 0
            }),
            ("a maximum of 2 channels on several rays", &|c| {
                mode(c) == VolumeMode::Maximum && several_rays(c) && c.view.channels.len() > 1
            }),
            ("a mean on several rays", &|c| mode(c) == VolumeMode::Mean && several_rays(c)),
            ("a face at the nearest sample", &|c| cut(c) && nearest(c)),
            ("a face in perspective", &|c| cut(c) && from_outside(c)),
            ("a face of a coarser level", &|c| cut(c) && c.level() > 0),
            ("thin matter of a coarser level", &|c| {
                composite(c) && c.level() > 0 && c.view.volume.density < 0.1
            }),
            ("a surface with gamma", &|c| {
                mode(c) == VolumeMode::Surface && c.view.channels[0].gamma > 1.5
            }),
            ("light in a window without width", &|c| {
                let window = c.view.channels[0].window;
                composite(c) && window.is_some_and(|window| window.width() == 0.0)
            }),
            ("a mode that is none for colours", &|c| colour(c) && mode(c) == VolumeMode::Maximum),
            ("a lit face in colour", &|c| {
                colour(c) && has_faces(c) && c.view.volume.lighting > 0.5
            }),
            ("colours of a coarser level", &|c| colour(c) && has_faces(c) && c.level() > 0),
        ];
        let is_missing = |shows: &Shows<'_>| !CASES.iter().any(shows);
        let missing = pairs.iter().filter(|(_, shows)| is_missing(shows)).map(|(what, _)| *what);
        assert_eq!(Vec::from_iter(missing), Vec::<&str>::new());
    }

    /// All values that a setting has in these scenes, in alphabetical order.
    fn values<T: Debug>(cases: &[&Case], setting: impl Fn(&Case) -> T) -> String {
        let values: BTreeSet<_> = cases.iter().map(|case| format!("{:?}", setting(case))).collect();
        Vec::from_iter(values).join(" ")
    }
}
