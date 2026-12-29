//! Scenes made by chance: every kind of data, setting and camera, and the awkward values
//! more often than chance would have it.

use lens_core::{
    Axis, Semantics, SourceInfo, Space, VoxelType, Window,
    camera::{Extent, PlaneCamera, Viewpoint, VolumeCamera},
    color::{ColorMap, Rgb},
    geometry::{Convention, SpaceFrame},
    glam::{DAffine3, DMat3, DQuat, DVec2, DVec3, UVec2, UVec3, uvec3},
    source::ChunkShape,
    view::{
        Camera, ChannelColor, Interpolation, Look, Mixing, Projection, Slab, Stage, View,
        VolumeMode,
    },
};
use lens_testkit::{Coarser, Dice, Phantom, Recipe, stage, view, viewport};

/// One viewport of one data set.
#[derive(Debug)]
pub(crate) struct Scene {
    pub(crate) phantom: Phantom,
    pub(crate) view: View,
    pub(crate) stage: Stage,
    pub(crate) camera: Camera,
}

/// How a scene is described when it fails.
impl std::fmt::Display for Scene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let info = &self.phantom.info;
        let look = self.stage.viewports[0].look;
        write!(
            f,
            "{look:?} {:?} {:?} {} levels {} {:?}{}",
            info.voxel,
            info.semantics,
            info.size(),
            info.levels.len(),
            self.view.interpolation,
            if info.no_data.is_some() { " no-data" } else { "" },
        )?;
        if look == Look::Volume {
            let volume = &self.view.volume;
            write!(f, " {:?} light {:.2}", volume.mode, volume.lighting)?;
            if let Camera::Volume(camera) = self.camera {
                let clipped = volume.clip != [[0.0, 1.0]; 3];
                let straight = camera.orientation.to_array().iter().all(|c| {
                    (c.abs() - 0.5).abs() < 1e-9
                        || c.abs() < 1e-9
                        || (c.abs() - 1.0).abs() < 1e-9
                        || (c.abs() - 0.5_f64.sqrt()).abs() < 1e-9
                });
                write!(
                    f,
                    "{}{}{}",
                    if camera.perspective().is_some() { " perspective" } else { "" },
                    if clipped { " clipped" } else { "" },
                    if straight { " straight" } else { "" }
                )?;
            }
        } else {
            write!(f, " slab {} {:?}", self.view.slab.slices, self.view.slab.projection)?;
        }
        Ok(())
    }
}

impl Scene {
    /// The same number always gives the same scene.
    pub(crate) fn new(seed: u64) -> Self {
        let dice = &mut Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5eed);
        let phantom = phantom(dice);
        let look = if phantom.info.is_volume() && dice.chance(0.6) {
            Look::Volume
        } else {
            dice.pick(&[Look::Z, Look::Z, Look::Y, Look::X])
        };
        Self::of(phantom, look, dice)
    }

    /// Given data, seen in some way.
    pub(crate) fn of(phantom: Phantom, look: Look, dice: &mut Dice) -> Self {
        let info = &phantom.info;
        let (width, height) = (dice.between(60, 110), dice.between(50, 100));
        let pixel_ratio = dice.pick(&[1.0, 1.0, 1.0, 2.0, 1.5]);
        let size = [width, height].map(|n| u32::try_from(n).unwrap());
        let mut stage = stage(size[0], size[1], Vec::new());
        stage.pixel_ratio = pixel_ratio;
        let logical = |n: u32| f64::from(n) / pixel_ratio;
        stage.viewports = vec![viewport(look, UVec2::from(size), pixel_ratio)];
        let mut view = settings(info, dice);
        for axis in Axis::ALL.into_iter().filter(|axis| look.normal() != Some(*axis)) {
            // Only the number along the line of sight counts.
            view.slab.slices[axis.index()] += 1;
        }
        let extent =
            Extent { logical: DVec2::new(logical(size[0]), logical(size[1])), pixel_ratio };
        let camera = match look.normal() {
            Some(normal) => Camera::Plane(plane(info, &view, normal, extent, dice)),
            None => Camera::Volume(volume(info, extent, dice)),
        };
        for channel in &mut view.channels {
            channel.marks = dice.chance(0.3);
            // In a volume rounding would decide on which side of it an interpolated value is.
            if look != Look::Volume && dice.chance(0.15) {
                channel.window = channel.window.map(|window| Window { high: window.low, ..window });
            }
        }
        Self { phantom, view, stage, camera }
    }

    pub(crate) fn extent(&self) -> Extent {
        self.stage.viewports[0].extent(self.stage.pixel_ratio)
    }
}

fn phantom(dice: &mut Dice) -> Phantom {
    let labels = dice.chance(0.2);
    let voxel = if labels {
        dice.pick(&[VoxelType::U32, VoxelType::U8, VoxelType::U16, VoxelType::I16])
    } else {
        dice.pick(&[VoxelType::U8, VoxelType::U16, VoxelType::I16, VoxelType::F32])
    };
    let mut edge = |most: u64| {
        let edge = match dice.below(4) {
            0 => dice.pick(&[1, 2, 8, 16, 63, 64, 65, 128, 129]).min(most),
            _ => dice.between(3, most),
        };
        u32::try_from(edge).unwrap()
    };
    let size = uvec3(edge(150), edge(140), edge(90));
    let factors = dice.pick(&[
        vec![],
        vec![],
        vec![uvec3(2, 2, 1), uvec3(4, 4, 2)],
        vec![uvec3(2, 2, 2), uvec3(4, 4, 4)],
        vec![uvec3(3, 2, 1)],
    ]);
    let channels = if labels { 1 } else { u32::try_from(dice.pick(&[1, 1, 2, 3, 5])).unwrap() };
    let (low, high) = match voxel {
        VoxelType::F32 => (-1.0, 3.0),
        VoxelType::I16 => (-1000.0, 3000.0),
        VoxelType::U16 => (0.0, 40_000.0),
        VoxelType::U8 | VoxelType::U32 => (0.0, 250.0),
    };
    let holes = dice.chance(0.3);
    let recipe = Recipe {
        size,
        voxel,
        channels,
        times: 1,
        factors,
        coarser: dice.pick(&[Coarser::Reduce, Coarser::Reduce, Coarser::Stride]),
        space: space(dice),
        semantics: if labels { Semantics::Labels } else { Semantics::Intensity },
        no_data: match voxel {
            VoxelType::F32 => None,
            _ if holes => Some(dice.pick(&[low, high, 7.0])),
            _ => None,
        },
        chunk: UVec3::splat(64),
        across: [None; 3],
    };
    let kind = dice.below(3);
    let bubble = DVec3::new(dice.unit(), dice.unit(), dice.unit());
    let seed = dice.roll();
    let shapes = (!labels).then(|| Phantom::shapes(&Recipe { factors: vec![], ..recipe.clone() }));
    let mut phantom = Phantom::new(&recipe, |at| {
        let place = u64::from(at.index.x) << 40 | u64::from(at.index.y) << 20;
        let mut noise = Dice(seed ^ place ^ u64::from(at.index.z) ^ u64::from(at.channel) << 60);
        if holes && (at.unit - bubble).length() < 0.3 {
            return f64::NAN;
        }
        if let Some(shapes) = &shapes {
            return match kind {
                0 => low + (high - low) * noise.unit(),
                _ => shapes.at(0, at.channel, at.index).unwrap_or(f64::NAN),
            };
        }
        let p = at.unit - 0.5;
        let label = match kind {
            0 if noise.chance(0.3) => f64::from(u32::try_from(noise.below(200)).unwrap()),
            0 => 0.0,
            _ if p.length() < 0.3 => 77.0,
            // In places whole bricks of it.
            _ if at.index.x >= 64 => 5.0,
            _ => 0.0,
        };
        if voxel == VoxelType::I16 { -label } else { label }
    });
    // A third has chunks for slices across x and y, which are drawn from planes and not from cubes.
    if seed.is_multiple_of(3) {
        let level = &mut phantom.info.levels[0];
        let ChunkShape { x, y, .. } = level.chunk;
        let flat = |x, y| Some(ChunkShape { x, y, ..level.chunk });
        level.across = [flat(x.min(8), y), flat(x, y.min(8)), None];
    }
    // Half of those with three channels are pictures in colour.
    if channels == 3 && seed.is_multiple_of(2) {
        phantom.info.semantics = Semantics::Rgb;
    }
    phantom
}

fn space(dice: &mut Dice) -> Space {
    let spacing = match dice.below(3) {
        0 => DVec3::ONE,
        1 => DVec3::new(0.7, 0.7, 2.5),
        _ => DVec3::new(dice.within(0.4, 2.0), dice.within(0.4, 2.0), dice.within(0.4, 4.0)),
    };
    let mut space = Space::from_spacing(spacing, None);
    if dice.chance(0.4) {
        let turn = DMat3::from_quat(orientation(dice));
        let mirror =
            DMat3::from_diagonal(DVec3::new(dice.pick(&[1.0, -1.0]), dice.pick(&[1.0, -1.0]), 1.0));
        let place = DVec3::new(dice.within(-200.0, 200.0), 30.0, dice.within(-900.0, 100.0));
        space.index_to_world =
            DAffine3::from_mat3_translation(turn * mirror * DMat3::from_diagonal(spacing), place);
        space.frame = SpaceFrame::Patient;
    }
    space
}

fn orientation(dice: &mut Dice) -> DQuat {
    let straight = Viewpoint::Front;
    match dice.below(3) {
        0 => VolumeCamera::orientation_for(SpaceFrame::Image, straight),
        1 => VolumeCamera::orientation_for(
            SpaceFrame::Image,
            dice.pick(&[Viewpoint::Top, Viewpoint::Side, Viewpoint::Tilted]),
        ),
        _ => {
            let axis =
                DVec3::new(dice.within(-1.0, 1.0), dice.within(-1.0, 1.0), dice.within(-1.0, 1.0));
            DQuat::from_axis_angle(axis.try_normalize().unwrap_or(DVec3::X), dice.within(0.0, 6.2))
        }
    }
}

fn settings(info: &SourceInfo, dice: &mut Dice) -> View {
    let (low, high) = match info.voxel {
        VoxelType::F32 => (-1.0, 3.0),
        VoxelType::I16 => (-1000.0, 3000.0),
        VoxelType::U16 => (0.0, 40_000.0),
        VoxelType::U8 | VoxelType::U32 => (0.0, 250.0),
    };
    let mut view = view(info, Window::new(low, high));
    for channel in &mut view.channels {
        let a = low + (high - low) * dice.within(-0.1, 0.6);
        let b = a + (high - low) * dice.pick(&[0.02, 0.3, 0.6, 1.0]);
        channel.window = Some(Window::new(a, b));
        channel.gamma = dice.pick(&[1.0, 1.0, 0.5, 2.2]);
        channel.invert = dice.chance(0.2);
        if dice.chance(0.3) {
            channel.color = ChannelColor::Map(dice.pick(&ColorMap::ALL));
        } else if dice.chance(0.2) {
            channel.color = ChannelColor::Solid(Rgb([200, 90, 30]));
        }
    }
    view.mixing = dice.pick(&[Mixing::Add, Mixing::Add, Mixing::Maximum]);
    view.interpolation =
        dice.pick(&[Interpolation::Linear, Interpolation::Linear, Interpolation::Nearest]);
    view.volume.interpolation = view.interpolation;
    view.convention =
        dice.pick(&[Convention::AsStored, Convention::Neurological, Convention::Radiological]);
    let last = info.size().as_dvec3() - 1.0;
    view.focus = (last * DVec3::new(dice.unit(), dice.unit(), dice.unit())).round();
    view.slab = Slab::of(
        u32::try_from(dice.pick(&[1, 1, 1, 2, 5, 12])).unwrap(),
        dice.pick(&[Projection::Maximum, Projection::Minimum, Projection::Mean]),
    );
    let volume = &mut view.volume;
    volume.mode = dice.pick(&[
        VolumeMode::Maximum,
        VolumeMode::Mean,
        VolumeMode::Composite,
        VolumeMode::Composite,
        VolumeMode::Surface,
    ]);
    volume.density = dice.pick(&[0.02, 0.3, 2.0]);
    volume.floor = dice.pick(&[0.0, 0.08, 0.3]);
    if info.voxel == VoxelType::U8 && dice.chance(0.2) {
        // Samples of 51 are exactly at the floor.
        volume.floor = 0.2;
        for channel in &mut view.channels {
            (channel.window, channel.gamma) = (Some(Window::new(0.0, 255.0)), 1.0);
        }
    }
    volume.surface = dice.pick(&[0.0, 0.3, 0.5, 1.0]);
    volume.lighting = dice.pick(&[0.0, 0.6, 1.0]);
    if dice.chance(0.4) {
        for range in &mut volume.clip {
            if dice.chance(0.6) {
                let a = dice.within(0.0, 0.8);
                *range = [a, a + dice.within(0.02, 1.0 - a)];
            }
        }
    }
    volume.cut_faces = dice.chance(0.7);
    view
}

fn plane(
    info: &SourceInfo,
    view: &View,
    normal: Axis,
    extent: Extent,
    dice: &mut Dice,
) -> PlaneCamera {
    let layout = info.space.layout(normal, view.convention);
    let mut camera = PlaneCamera::fit(layout, &info.space, info.size(), extent, 4.0);
    let native = PlaneCamera::native_scale(normal, &info.space, extent.pixel_ratio);
    match dice.below(4) {
        0 => {}
        1 => camera.scale = native * dice.pick(&[0.125, 0.25, 0.5, 1.0, 2.0, 3.0]),
        2 => camera.scale *= dice.within(0.05, 1.0),
        _ => camera.scale *= dice.within(1.0, 4.0),
    }
    if dice.chance(0.6) {
        let last = info.size().as_dvec3() - 1.0;
        camera.center = last * DVec3::new(dice.unit(), dice.unit(), dice.unit());
        if dice.chance(0.5) {
            camera.center = camera.center.round();
        }
    }
    camera
}

fn volume(info: &SourceInfo, extent: Extent, dice: &mut Dice) -> VolumeCamera {
    let mut camera = VolumeCamera::fit(&info.space, info.size(), extent, Viewpoint::Tilted, 4.0);
    camera.orientation = orientation(dice);
    if dice.chance(0.5) {
        camera.scale *= dice.within(0.1, 1.5);
        let half = info.size().as_dvec3() / 2.0;
        let place = half + half * DVec3::new(dice.within(-0.6, 0.6), dice.within(-0.6, 0.6), 0.0);
        camera.center = info.space.index_to_world.transform_point3(place);
    } else if dice.chance(0.4) {
        // A whole number of pixels per sample.
        camera.scale = info.space.finest_spacing() * extent.pixel_ratio / dice.pick(&[1.0, 2.0]);
    } else if dice.chance(0.3) {
        // Many rays in a pixel.
        camera.scale *= dice.within(1.5, 5.0);
    }
    camera.field_of_view = dice.pick(&[None, None, Some(30.0), Some(70.0)]);
    camera
}
