//! Projections, transparent matter, surfaces and label volumes.

use std::f64::consts::{FRAC_PI_4, PI};

use lens_core::{
    Semantics, Space, SpaceFrame, ValueScale, VoxelType, Window,
    camera::{Viewpoint, VolumeCamera},
    color::{ColorMap, Rgb},
    glam::{DAffine3, DMat3, DVec3, UVec3},
    view::{ChannelColor, Interpolation, Mixing, View, VolumeMode},
};

use super::{
    Case,
    patterns::{cell, hills, letter, noise, recipe, rough_hills, with_holes},
};
use crate::{At, Coarser, Phantom, Recipe};

pub(super) fn cases() -> Vec<Case> {
    let groups = [
        straight_projections(),
        maxima(),
        rays_per_pixel(),
        means(),
        colours(),
        composites(),
        settings(),
        cuts(),
        bricks(),
        surfaces(),
        labels(),
    ];
    groups.into_iter().flatten().collect()
}

/// Fits into the picture from every side with one ray per pixel.
const SMALL: [u32; 3] = [44, 36, 30];
/// Slices that are 7 times as far apart as the samples in them, as from many scanners.
const THICK: [u32; 3] = [60, 50, 12];
/// Several bricks of 64 samples along every axis.
const LARGE: [u32; 3] = [136, 80, 72];
/// Shows the lower side of every axis, as most cameras do.
const TILT: [f64; 2] = [0.6, -0.45];

fn nearest(view: &mut View) {
    view.volume.interpolation = Interpolation::Nearest;
}

fn thick(voxel: VoxelType) -> Recipe {
    Recipe { space: Space::from_spacing(DVec3::new(0.7, 0.7, 5.0), None), ..recipe(voxel, THICK) }
}

/// With two coarser levels, each half as fine as the one before.
fn with_levels(voxel: VoxelType, size: [u32; 3], coarser: Coarser) -> Recipe {
    Recipe { factors: vec![UVec3::splat(2), UVec3::splat(4)], coarser, ..recipe(voxel, size) }
}

/// Puts the eye into the data, 10 world units before its middle.
fn inside(camera: &mut VolumeCamera) {
    camera.field_of_view = Some(80.0);
    // Half the picture is 32 pixels high and fills half the field of view.
    camera.scale = 10.0 * 40_f64.to_radians().tan() / 32.0;
}

fn straight_projections() -> Vec<Case> {
    let bytes = Phantom::new(&recipe(VoxelType::U8, [60, 48, 20]), |at| 255.0 * noise(at));
    let words = Phantom::new(&recipe(VoxelType::U16, [60, 48, 20]), |at| 4e4 * noise(at));
    let stretched = |z| {
        let space = Space::from_spacing(DVec3::new(1.0, 1.0, z), None);
        Recipe { space, ..recipe(VoxelType::U8, [50, 44, 30]) }
    };
    // The letter is in the half that is nearer to the viewer, dark noise in the other one.
    let top = Phantom::new(&stretched(1.7), |at| {
        let is_near = at.unit.y < 0.5;
        255.0 * if is_near { letter(at.unit.x, 1.0 - at.unit.z) } else { 0.5 * noise(at) }
    });
    let side = Phantom::new(&stretched(1.7), |at| {
        let is_near = at.unit.x < 0.5;
        255.0 * if is_near { letter(1.0 - at.unit.z, at.unit.y) } else { 0.5 * noise(at) }
    });
    let mut on_edges = Phantom::new(&recipe(VoxelType::U8, [40, 34, 12]), |at| 255.0 * noise(at));
    on_edges.info.space = Space::from_spacing(DVec3::splat(0.7), None);
    let from = |viewpoint| {
        move |camera: &mut VolumeCamera| {
            camera.orientation = VolumeCamera::orientation_for(SpaceFrame::Image, viewpoint);
        }
    };
    let (maximum, mean) = (VolumeMode::Maximum, VolumeMode::Mean);
    vec![
        Case::volume("maximum-from-the-front", bytes, [0.0, 255.0], maximum, [0.0; 2], 1.0),
        Case::volume("maximum-from-above", top, [3.3, 238.7], maximum, [0.0; 2], 0.9)
            .seen(from(Viewpoint::Top)),
        Case::volume("maximum-from-the-side", side, [3.3, 238.7], maximum, [0.0; 2], 0.9)
            .seen(from(Viewpoint::Side))
            .with(nearest),
        // Every third row and column of rays runs along an edge between samples, two of them
        // along the outer edges of the data.
        Case::volume("maximum-rays-on-edges", on_edges, [3.3, 251.7], maximum, [0.0; 2], 1.4 / 3.0)
            .seen(|camera| camera.center = DVec3::new(18.5, 16.5, 5.5) * 0.7)
            .with(nearest),
        Case::volume("mean-from-the-front", words, [12_000.3, 28_000.7], mean, [0.0; 2], 1.0),
    ]
}

fn maxima() -> Vec<Case> {
    let two = Phantom::shapes(&Recipe { channels: 2, ..thick(VoxelType::U16) });
    let signed = Phantom::shapes(&recipe(VoxelType::I16, SMALL));
    let mut falling =
        Phantom::new(&recipe(VoxelType::I16, SMALL), |at| 4000.0 * rough_hills(at) - 1000.0);
    falling.info.channels[0].scale = ValueScale::new(-0.5, 700.0).unwrap();
    let floats = Phantom::shapes(&recipe(VoxelType::F32, SMALL));
    let four = Recipe { channels: 4, ..recipe(VoxelType::U8, SMALL) };
    let four = Phantom::new(&four, |at| 250.0 * rough_hills(at));
    let holes = Recipe { no_data: Some(0.0), ..recipe(VoxelType::U16, SMALL) };
    let holes = Phantom::new(&holes, |at| with_holes(at, 1000.0 + 39_000.0 * noise(at)));
    // The first coarser level keeps all slices, as they are twice as far apart as the samples.
    let averages = Recipe {
        factors: vec![UVec3::new(2, 2, 1), UVec3::new(4, 4, 2)],
        coarser: Coarser::Reduce,
        space: Space::from_spacing(DVec3::new(1.0, 1.0, 1.9), None),
        ..recipe(VoxelType::U16, [90, 70, 26])
    };
    let averages = Phantom::shapes(&averages);
    let diagonal = 0.5_f64.sqrt().atan() + 1e-9;
    let (mode, window) = (VolumeMode::Maximum, [700.3, 39_000.7]);
    vec![
        Case::volume("maximum-tilted", two, window, mode, TILT, 0.7),
        Case::volume("maximum-tilted-nearest", signed, [-900.3, 2900.7], mode, [-0.5, 0.35], 0.6)
            .with(nearest),
        Case::volume("maximum-negative-slope-inverted", falling, [-700.3, 1100.7], mode, TILT, 0.9)
            .with(|view| view.channels[0].invert = true),
        // With 2 × 2 rays for each pixel.
        Case::volume("maximum-in-perspective", floats, [-0.93, 2.91], mode, TILT, 1.2)
            .seen(|camera| camera.field_of_view = Some(70.0)),
        Case::volume("maximum-of-4-channels", four, [70.3, 236.7], mode, [2.2, 0.3], 0.9).with(
            |view| {
                view.mixing = Mixing::Maximum;
                view.channels[1].gamma = 0.5;
                view.channels[2].window = Some(Window { low: 236.7, high: 70.3 });
                view.channels[3].invert = true;
            },
        ),
        // The rays cross y and z as fast as x, or by a rounding error faster. The main axis is x.
        Case::volume("maximum-with-holes", holes, window, mode, [FRAC_PI_4 - 1e-9, diagonal], 0.8),
        Case::volume("maximum-of-level-1", averages, window, mode, TILT, 2.05),
    ]
}

/// More than one ray for a pixel, down to objects that one ray in the middle would miss.
fn rays_per_pixel() -> Vec<Case> {
    let specks = Phantom::new(&recipe(VoxelType::U8, [100, 90, 30]), |at| {
        if noise(at) < 0.0015 { 250.0 } else { 60.0 * hills(at) }
    });
    // Every channel has lines of its own, so its largest value is on another ray.
    let lines = |channels, voxel, size| {
        Phantom::new(&Recipe { channels, ..recipe(voxel, size) }, move |at: At| {
            let UVec3 { x, y, z } = at.index;
            let (row, column) = (20 + 7 * at.channel, 33 + 9 * at.channel);
            let is_line = z == 5 && (y == row || x == column || (x + y) % 71 == 3);
            if is_line { 250.0 } else { 80.0 * rough_hills(at) }
        })
    };
    let two = Phantom::shapes(&recipe(VoxelType::U16, [90, 70, 40]));
    let mode = VolumeMode::Maximum;
    let few = lines(2, VoxelType::U8, [136, 100, 20]);
    let many = lines(1, VoxelType::I16, [420, 300, 8]);
    vec![
        Case::volume("maximum-of-2-by-2-rays", specks, [3.3, 251.7], mode, [0.3, 0.2], 1.7),
        Case::volume("maximum-of-5-by-5-rays", few, [3.3, 251.7], mode, [0.4, 0.1], 4.4)
            .on(64, 64, 1.0),
        // The most, although a pixel is 11 samples wide.
        Case::volume("maximum-of-8-by-8-rays", many, [3.3, 251.7], mode, [0.2, -0.3], 11.3)
            .on(64, 64, 1.0),
        Case::volume(
            "composite-of-2-by-2-rays",
            two,
            [2000.3, 30_000.7],
            VolumeMode::Composite,
            [0.7, -0.4],
            1.6,
        )
        .with(|view| view.volume.lighting = 1.0),
    ]
}

fn means() -> Vec<Case> {
    let floats = Phantom::shapes(&thick(VoxelType::F32));
    let coarse = Phantom::shapes(&with_levels(VoxelType::U8, [61, 51, 41], Coarser::Reduce));
    let holes = Phantom::new(&recipe(VoxelType::F32, SMALL), |at| with_holes(at, rough_hills(at)));
    let mut signed = Phantom::shapes(&recipe(VoxelType::I16, [100, 80, 30]));
    signed.info.space = Space::from_spacing(DVec3::splat(0.1), None);
    let words = Phantom::shapes(&recipe(VoxelType::U16, SMALL));
    let mode = VolumeMode::Mean;
    vec![
        Case::volume("mean-tilted", floats, [-0.93, 1.21], mode, TILT, 0.7),
        // The cuts go through the middle of coarse samples.
        Case::volume("mean-of-a-part-of-level-1", coarse, [3.3, 171.7], mode, TILT, 2.05)
            .on(64, 64, 1.0)
            .with(|view| view.volume.clip = [[0.12, 1.0], [0.0, 0.81], [0.32, 0.76]]),
        Case::volume("mean-with-holes", holes, [0.21, 0.79], mode, [-0.4, 0.8], 0.9),
        // A pixel is 3 samples wide, but 0.1 * 3.0 / 0.1 is a little more than that.
        Case::volume("mean-of-3-by-3-rays", signed, [-900.3, 1100.7], mode, [0.5, 0.3], 0.1 * 3.0)
            .with(nearest),
        Case::volume("mean-from-inside", words, [700.3, 27_000.7], mode, [1.1, 0.2], 1.0)
            .seen(inside),
    ]
}

/// Red, green and blue of the same matter.
fn colours() -> Vec<Case> {
    let colours = |recipe| Recipe { semantics: Semantics::Rgb, channels: 3, ..recipe };
    let bright = Phantom::new(&colours(recipe(VoxelType::U8, SMALL)), |at| 255.0 * hills(at));
    let dark = Phantom::new(&colours(recipe(VoxelType::U8, SMALL)), |at| 60.0 * rough_hills(at));
    let deep = Phantom::new(&colours(thick(VoxelType::U16)), |at| 40_000.0 * hills(at));
    let levels = with_levels(VoxelType::U8, [90, 74, 62], Coarser::Reduce);
    let levels = Phantom::new(&colours(levels), |at| 255.0 * rough_hills(at));
    let (maximum, matter) = (VolumeMode::Maximum, VolumeMode::Composite);
    vec![
        // The largest red, green and blue are not one colour. The mean is drawn.
        Case::volume("mean-of-a-colour-volume", bright, [3.3, 251.7], maximum, TILT, 0.9),
        Case::volume("composite-in-colour", dark, [0.0, 47.3], matter, [2.5, 0.4], 0.9)
            .with(|view| view.volume.density = 0.3),
        Case::volume("cut-in-colour", deep, [0.0, 36_000.7], matter, TILT, 1.0)
            .with(|view| view.volume.clip[2] = [0.3, 1.0])
            .with(|view| (view.volume.density, view.volume.lighting) = (0.2, 1.0)),
        Case::volume("cut-in-colour-in-level-1", levels, [0.0, 220.3], matter, TILT, 2.05)
            .on(64, 64, 1.0)
            .with(|view| view.volume.clip = [[0.0, 0.8], [0.3, 1.0], [0.4, 1.0]]),
    ]
}

fn composites() -> Vec<Case> {
    let words = Phantom::shapes(&recipe(VoxelType::U16, SMALL));
    let bytes = Phantom::new(&recipe(VoxelType::U8, [60, 48, 20]), |at| 250.0 * rough_hills(at));
    let mut two = Recipe { channels: 2, ..recipe(VoxelType::U8, SMALL) };
    // The finest distance is the one along z.
    two.space = Space::from_spacing(DVec3::new(1.5, 1.2, 0.8), None);
    let two = Phantom::shapes(&two);
    let four = Recipe { channels: 4, ..recipe(VoxelType::U16, SMALL) };
    let four = Phantom::new(&four, |at| 40_000.0 * hills(at));
    // Neither right angles nor equal distances, and far from the origin.
    let mut sheared = Phantom::shapes(&recipe(VoxelType::I16, SMALL));
    let axes = DMat3::from_cols(
        DVec3::new(0.9, 0.1, 0.0),
        DVec3::new(0.2, 1.1, 0.0),
        DVec3::new(0.0, 0.5, 1.6),
    );
    let axes = DMat3::from_axis_angle(DVec3::new(0.6, 0.8, 0.0), 0.7) * axes;
    let far = DVec3::new(2e5, -7e5, 4e5);
    sheared.info.space.index_to_world = DAffine3::from_mat3_translation(axes, far);
    let hollow = Phantom::new(&recipe(VoxelType::U8, SMALL), |at| 250.0 * hills(at));
    let floats = Phantom::shapes(&recipe(VoxelType::F32, SMALL));
    let film = Recipe { times: 2, ..recipe(VoxelType::U16, SMALL) };
    let film = Phantom::shapes(&film);
    // Thin, and brighter towards the middle by about 0.01 of the window per finest sample. The
    // light has about half of its effect.
    let mist = with_levels(VoxelType::U16, [120, 100, 80], Coarser::Reduce);
    let mist = Phantom::new(&mist, |at| {
        40_000.0 * (1.0 - 1.1 * (at.unit - 0.5).length() - 0.03 * noise(at))
    });
    let signed = Phantom::new(&recipe(VoxelType::I16, SMALL), |at| 900.0 * (hills(at) - 0.5));
    // Every other layer has a fifth of the brightness, which is the floor.
    let striped = Phantom::new(&recipe(VoxelType::U8, SMALL), |at| {
        if at.index.z.is_multiple_of(2) { 51.0 } else { 51.0 + 150.0 * hills(at) }
    });
    let (mode, window) = (VolumeMode::Composite, [2000.3, 30_000.7]);
    vec![
        Case::volume("composite-tilted", words, window, mode, TILT, 0.9),
        Case::volume("composite-from-the-front", bytes, [90.3, 230.7], mode, [0.0; 2], 1.0)
            .with(|view| view.volume.density = 0.3),
        // Both channels together are brighter than white.
        Case::volume("composite-of-2-channels", two, [10.3, 190.7], mode, [2.5, 0.4], 1.3).with(
            |view| {
                view.channels[0].color = ChannelColor::Solid(Rgb([255, 200, 120]));
                view.channels[1].color = ChannelColor::Solid(Rgb([130, 190, 255]));
                view.channels[1].invert = true;
                view.channels[1].window = Some(Window::new(90.3, 200.7));
                view.channels[0].gamma = 1.6;
            },
        ),
        // Often two channels are equally bright, because both are above their windows.
        Case::volume("composite-of-4-channels", four, [24_000.3, 30_000.7], mode, TILT, 0.9)
            .with(|view| view.mixing = Mixing::Maximum),
        Case::volume("composite-of-a-sheared-grid", sheared, [-600.3, 2100.7], mode, TILT, 1.1),
        Case::volume("composite-nearest", hollow, [150.3, 241.7], mode, [-0.7, -0.3], 0.7)
            .with(nearest)
            .with(|view| view.volume.density = 0.7),
        Case::volume("composite-in-perspective", floats, [-0.83, 2.11], mode, TILT, 0.8)
            .with(|view| view.channels[0].color = ChannelColor::Map(ColorMap::Magma))
            .seen(|camera| camera.field_of_view = Some(45.0)),
        Case::volume("composite-of-level-2", mist, [-500.3, 39_000.7], mode, TILT, 4.1)
            .on(64, 64, 1.0)
            .with(|view| (view.volume.density, view.volume.lighting) = (0.04, 1.0)),
        // Everything above 0 is white. The change of brightness is larger than an f32 can square.
        // All other layers are exactly at the floor: not matter, so no light goes on from them.
        Case::volume("composite-window-without-width", signed, [0.0; 2], mode, [-0.6, 0.4], 0.9)
            .with(|view| (view.volume.density, view.volume.floor) = (0.4, 0.0)),
        // No light goes on from a layer at the floor, on whichever side of it rounding puts it.
        Case::volume("composite-at-the-floor", striped, [0.0, 255.0], mode, [0.2, -0.3], 0.9)
            .with(|view| (view.volume.density, view.volume.floor) = (0.3, 0.2))
            .with(|view| view.volume.lighting = 1.0),
        Case::volume("composite-at-another-time", film, window, mode, TILT, 1.35)
            .on(108, 96, 1.5)
            .with(|view| view.time = 1),
    ]
}

/// Settings of the composite at and near their limits.
fn settings() -> Vec<Case> {
    let words = || Phantom::shapes(&recipe(VoxelType::U16, SMALL));
    let rough = Phantom::new(&recipe(VoxelType::F32, SMALL), rough_hills);
    let (mode, window) = (VolumeMode::Composite, [2000.3, 30_000.7]);
    vec![
        // Nothing but the faces of the cuts.
        Case::volume("composite-density-0", words(), window, mode, TILT, 0.9).with(|view| {
            view.volume.density = 0.0;
            view.volume.clip[2] = [0.47, 1.0];
        }),
        // More than 1000 is 1000.
        Case::volume("composite-density-1000", rough, [0.41, 0.83], mode, TILT, 0.9)
            .with(|view| view.volume.density = 1e4),
        // Only what is as bright as the end of the window.
        Case::volume("composite-floor-1", words(), [2000.3, 24_000.7], mode, TILT, 0.5)
            .with(|view| (view.volume.density, view.volume.floor) = (0.4, 1.0)),
        // The cuts are less than half a slice, so there are none, and no faces.
        Case::volume("composite-floor-0-unlit", words(), window, mode, TILT, 0.9)
            .with(|view| (view.volume.floor, view.volume.lighting) = (-0.5, f64::NAN))
            .with(|view| view.volume.clip = [[0.01, 0.99]; 3]),
    ]
}

fn cuts() -> Vec<Case> {
    let words = || Phantom::shapes(&recipe(VoxelType::U16, SMALL));
    let two = Phantom::shapes(&Recipe { channels: 2, ..recipe(VoxelType::U16, SMALL) });
    let mut coarse = Phantom::shapes(&with_levels(VoxelType::U16, [130, 109, 90], Coarser::Stride));
    // As after rounding in a file.
    coarse.info.levels[2].geometry.offset += 1e-9;
    let fourths = Recipe {
        factors: vec![UVec3::splat(4)],
        coarser: Coarser::Stride,
        ..recipe(VoxelType::U16, [176, 144, 24])
    };
    let fourths = Phantom::new(&fourths, |at| 40_000.0 * rough_hills(at));
    let holes = Phantom::new(&recipe(VoxelType::F32, SMALL), |at| with_holes(at, rough_hills(at)));
    let eyed = Phantom::new(&recipe(VoxelType::U8, SMALL), |at| 250.0 * rough_hills(at));
    let lower = [[0.2, 1.0], [0.25, 1.0], [0.3, 1.0]];
    let last_slice = |view: &mut View| view.volume.clip[2] = [1.0, 1.0];
    let (mode, window, bright) = (VolumeMode::Composite, [2000.3, 30_000.7], [700.3, 39_000.7]);
    vec![
        Case::volume("cut-with-3-faces", words(), window, mode, TILT, 0.9)
            .with(|view| view.volume.clip = lower),
        // From the opposite side, through the upper ends of the box.
        Case::volume("cut-with-3-upper-faces", two, window, mode, [PI + 0.5, 0.4], 0.6)
            .with(nearest)
            .with(|view| view.volume.clip = [[0.0, 0.8], [0.0, 0.75], [0.0, 0.7]]),
        Case::volume("cut-without-faces", words(), window, mode, TILT, 0.9)
            .with(|view| view.volume.clip = lower)
            .with(|view| view.volume.cut_faces = false),
        Case::volume("cut-to-1-slice", words(), window, mode, TILT, 0.9)
            .with(|view| view.volume.clip[2] = [0.5, 0.5])
            .with(|view| (view.volume.cut_faces, view.volume.density) = (false, 0.8)),
        // Slices 26, 54 and 34 are the first ones that stay. The level has every fourth, and these
        // lie exactly between two of them. Each belongs to the next one, but begins in the one
        // before.
        Case::volume("cut-in-level-2", coarse, window, mode, TILT, 4.1)
            .on(64, 64, 1.0)
            .with(|view| view.volume.clip = [[0.2, 1.0], [0.495, 1.0], [0.38, 1.0]]),
        // Nothing but the last slice. The level has no sample there, so its last ones count.
        Case::volume("cut-beyond-the-last-sample", fourths.clone(), bright, mode, TILT, 4.1)
            .with(last_slice),
        Case::volume(
            "maximum-beyond-the-last-sample",
            fourths,
            bright,
            VolumeMode::Maximum,
            TILT,
            4.1,
        )
        .with(last_slice),
        // In perspective, but from outside.
        Case::volume("cut-through-holes", holes, [0.21, 0.87], mode, TILT, 0.8)
            .with(|view| view.volume.clip = lower)
            .seen(|camera| camera.field_of_view = Some(45.0)),
        // An eye in the data does not see the face that it has passed.
        Case::volume("cut-from-inside", eyed, [110.3, 230.7], mode, [0.4, 0.2], 1.0)
            .seen(inside)
            .with(|view| view.volume.clip[2] = [0.1, 0.8])
            .with(|view| view.volume.density = 0.3),
    ]
}

/// Volumes of several bricks. Borders between bricks must not show.
fn bricks() -> Vec<Case> {
    let place = |at: At| (at.index / 64).to_array();
    let empty = Recipe { no_data: Some(-1000.0), ..recipe(VoxelType::I16, LARGE) };
    let empty = Phantom::new(&empty, |at| match place(at) {
        [1, 0, 0] | [0, 1, 0] | [2, 1, 1] => f64::NAN,
        _ => 3000.0 * rough_hills(at),
    });
    let uniform = Phantom::new(&recipe(VoxelType::U8, LARGE), |at| match place(at) {
        [0, 0, 0] => 170.0,
        [1, 0, 0] => 20.0,
        [1, 1, 0] | [2, 0, 1] => 120.0,
        _ => 200.0 * rough_hills(at),
    });
    let mode = VolumeMode::Composite;
    vec![
        Case::volume("bricks-without-values", empty, [1300.3, 2600.7], mode, TILT, 0.95),
        Case::volume("bricks-of-one-value", uniform, [90.3, 190.7], mode, [0.4, -0.5], 0.95)
            .with(|view| view.volume.density = 0.04),
    ]
}

fn surfaces() -> Vec<Case> {
    let words = || Phantom::shapes(&recipe(VoxelType::U16, SMALL));
    let slices = Phantom::shapes(&thick(VoxelType::U16));
    let two = Recipe { channels: 2, ..recipe(VoxelType::U8, SMALL) };
    let two = Phantom::new(&two, |at| {
        let ripple = (at.unit.x * 27.0).sin() * (at.unit.y * 21.0).cos();
        let ripple = if at.channel == 0 { 0.0 } else { 0.04 * ripple };
        250.0 * (hills(At { channel: 0, ..at }) + ripple)
    });
    let signed = Phantom::shapes(&recipe(VoxelType::I16, SMALL));
    let cave = Phantom::new(&recipe(VoxelType::F32, SMALL), hills);
    let holes = || Phantom::new(&recipe(VoxelType::F32, SMALL), |at| with_holes(at, hills(at)));
    let steps = with_levels(VoxelType::U16, [91, 71, 51], Coarser::Stride);
    let steps = Phantom::new(&steps, |at| 40_000.0 * hills(at));
    let mut falling =
        Phantom::new(&recipe(VoxelType::I16, LARGE), |at| 1000.0 - 1000.0 * rough_hills(at));
    falling.info.channels[0].scale = ValueScale::new(-1.0, 1000.0).unwrap();
    let (mode, window) = (VolumeMode::Surface, [2000.3, 30_000.7]);
    vec![
        Case::volume("surface-tilted", slices, window, mode, TILT, 0.6),
        // Gamma comes before the threshold.
        Case::volume("surface-cut-open", words(), window, mode, TILT, 0.5)
            .with(|view| view.volume.clip = [[0.3, 1.0], [0.2, 1.0], [0.57, 1.0]])
            .with(|view| view.channels[0].gamma = 2.2),
        // Each channel is in front of the other one in places, mostly by less than a step.
        Case::volume("surface-of-2-channels", two, [30.3, 230.7], mode, [2.5, 0.4], 0.9)
            .with(|view| view.volume.surface = 0.6),
        Case::volume("surface-nearest", signed, [-600.3, 2100.7], mode, TILT, 0.6).with(nearest),
        Case::volume("surface-from-inside", cave, [0.21, 1.03], mode, [0.9, 0.3], 1.0).seen(inside),
        // Next to a hole the inverted channel is dark, which is the high end of the window.
        Case::volume("surface-with-holes-inverted", holes(), [0.11, 0.97], mode, [-0.4, 0.7], 0.9)
            .with(|view| view.channels[0].invert = true),
        // Everything that has a value.
        Case::volume("surface-at-0", holes(), [0.11, 0.97], mode, [-0.4, 0.7], 0.9)
            .with(|view| view.volume.surface = 0.0),
        Case::volume("surface-of-every-second-sample", steps, window, mode, TILT, 2.05),
        Case::volume("surface-across-bricks", falling, [100.3, 1300.7], mode, TILT, 0.95),
        // The object is brighter than the end of the window, so a threshold of 1 is inside it.
        Case::volume("surface-at-1-fully-lit", words(), [2000.3, 24_000.7], mode, TILT, 0.5)
            .with(|view| (view.volume.surface, view.volume.lighting) = (1.0, 1.0)),
    ]
}

fn labels() -> Vec<Case> {
    let labels = |voxel, size| Recipe { semantics: Semantics::Labels, ..recipe(voxel, size) };
    let only_some = |label: u32| if label.is_multiple_of(3) { label } else { 0 };
    // Numbers that an f32 cannot hold. The second one stands for no data. The file has it as -9999.
    let no_data = Some(-9999.0);
    let large = Recipe { semantics: Semantics::Labels, no_data, ..thick(VoxelType::U32) };
    let large = Phantom::new(&large, |at| match only_some(cell(at, 7.0)) {
        0 => 0.0,
        label => 4_294_957_296.0 + f64::from(label / 3 % 8),
    });
    let two = Recipe { channels: 2, ..labels(VoxelType::U16, SMALL) };
    let two = Phantom::new(&two, |at| f64::from(cell(at, if at.channel == 0 { 5.0 } else { 7.0 })));
    let factors = vec![UVec3::splat(2)];
    // In level 1 the last 11 columns are a brick of their own, with a single label.
    let below = Recipe { factors, ..labels(VoxelType::I16, [150, 63, 55]) };
    let below = Phantom::new(&below, |at| match at.index.x {
        128.. => -7.0,
        _ => -f64::from(only_some(cell(at, 13.0))),
    });
    let bytes = Recipe { no_data: Some(255.0), ..labels(VoxelType::U8, SMALL) };
    let bytes =
        Phantom::new(&bytes, |at| with_holes(at, f64::from(only_some(cell(at, 8.0)) % 255)));
    // Tilted sheets, one sample thin, across the borders of bricks.
    let sheets = Phantom::new(&labels(VoxelType::U16, LARGE), |at| {
        let p = at.index.as_dvec3();
        let height = 0.35 * p.x + 0.2 * p.y - p.z;
        let is_sheet = height.rem_euclid(24.0) < 1.0 && at.index.x % 20 < 14;
        if is_sheet { f64::from(1 + at.index.x / 20) } else { 0.0 }
    });
    let (mode, codes) = (VolumeMode::Composite, [0.0, 1.0]);
    vec![
        Case::volume("label-volume", large, codes, mode, TILT, 0.7),
        // Of two channels, the first one is hidden.
        Case::volume("label-volume-cut-open", two, codes, mode, [-0.6, 0.4], 0.9)
            .with(|view| view.channels = view.channels.split_off(1))
            .with(|view| view.volume.clip = [[0.0, 0.8], [0.3, 1.0], [0.4, 1.0]]),
        Case::volume("label-volume-below-0", below, codes, mode, [0.5, 0.35], 2.05).on(96, 64, 1.0),
        Case::volume("label-volume-from-inside", bytes, codes, mode, [0.7, -0.3], 1.0).seen(inside),
        Case::volume("label-sheets", sheets, codes, mode, [0.5, -0.4], 0.95)
            .with(|view| view.volume.lighting = 1.0),
    ]
}
