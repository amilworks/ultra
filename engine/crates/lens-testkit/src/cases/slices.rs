//! Slices, slabs, label images and colour pictures.

use lens_core::{
    Axis, Convention, Semantics, Space, SpaceFrame, ValueScale, VoxelType, Window,
    color::{ColorMap, Rgb},
    glam::{DAffine3, DMat3, DVec3, UVec3},
    view::{ChannelColor, Interpolation, Mixing, Projection, Slab, View},
};

use super::{
    Case,
    patterns::{cell, head, hills, letter, noise, recipe, rough_hills, with_holes},
};
use crate::{At, Coarser, Phantom, Recipe, Tolerance};

pub(super) fn cases() -> Vec<Case> {
    let groups = [
        sample_types(),
        tones(),
        marks(),
        thresholds(),
        holes(),
        channels(),
        zooms(),
        levels(),
        looks(),
        edges(),
        slabs(),
        labels(),
        colour_pictures(),
        screens(),
        flat_chunks(),
    ];
    groups.into_iter().flatten().collect()
}

fn nearest(view: &mut View) {
    view.interpolation = Interpolation::Nearest;
}

/// Random codes of every size from `low` to `high`.
fn random(voxel: VoxelType, size: [u32; 3], [low, high]: [f64; 2]) -> Phantom {
    Phantom::new(&recipe(voxel, size), |at| low + (high - low) * noise(at))
}

fn sample_types() -> Vec<Case> {
    let size = [150, 100, 3];
    let hills = Phantom::new(&recipe(VoxelType::I16, size), |at| 4000.0 * rough_hills(at) - 1000.0);
    let missing = Phantom::new(&recipe(VoxelType::F32, size), |at| match noise(at) {
        n if n < 0.16 => f64::NAN,
        n => 3.0 * n - 1.0,
    });
    let far = Phantom::new(&recipe(VoxelType::F32, size), |at| 1e5 + 50.0 * rough_hills(at));
    let u8 = random(VoxelType::U8, size, [0.0, 255.0]);
    let u16 = random(VoxelType::U16, size, [900.0, 1400.0]);
    let bright = random(VoxelType::U16, size, [65_380.0, 65_535.0]);
    let z = Axis::Z;
    vec![
        Case::slice("slice-u8-nearest", u8, [0.0, 255.0], z, [66.3, 63.2, 1.0], 0.27)
            .with(nearest)
            .within(Tolerance::NONE),
        Case::slice("slice-u16-in-255-codes", u16, [1000.0, 1255.0], z, [66.3, 63.2, 0.0], 0.31)
            .with(nearest)
            .within(Tolerance::NONE),
        Case::slice("slice-i16", hills, [-300.3, 2300.7], z, [64.4, 60.1, 1.0], 0.23),
        Case::slice("slice-f32-missing", missing, [-0.83, 1.91], z, [30.3, 63.8, 2.0], 0.19),
        Case::slice("slice-f32-far-from-0", far, [100_005.3, 100_041.7], z, [70.1, 50.2, 1.0], 0.4),
        Case::slice(
            "slice-u16-largest-codes",
            bright,
            [65_390.7, 65_534.2],
            z,
            [127.6, 40.3, 1.0],
            0.3,
        ),
    ]
}

fn tones() -> Vec<Case> {
    let size = [90, 70, 1];
    let center = [44.2, 34.6, 0.0];
    let flat = random(VoxelType::U8, size, [120.0, 136.0]);
    let mut falling =
        Phantom::new(&recipe(VoxelType::I16, size), |at| 4000.0 * rough_hills(at) - 1000.0);
    falling.info.channels[0].scale = ValueScale::new(-0.5, 700.0).unwrap();
    let ramp = Phantom::new(&recipe(VoxelType::F32, size), |at| at.unit.x + 0.1 * hills(at));
    vec![
        Case::slice("window-without-width", flat, [128.0; 2], Axis::Z, center, 0.3).with(nearest),
        Case::slice("negative-slope-inverted", falling, [-500.3, 900.7], Axis::Z, center, 0.5)
            .with(|view| {
                view.channels[0].invert = true;
                view.channels[0].gamma = 1.8;
            }),
        // The low end of the window is above the high one, so bright and dark change places.
        Case::slice("gamma-above-1-reversed", ramp, [0.93, 0.1], Axis::Z, center, 0.8).with(
            |view| {
                view.channels[0].color = ChannelColor::Map(ColorMap::Inferno);
                view.channels[0].gamma = 2.6;
            },
        ),
    ]
}

/// Values outside of the window have colours of their own.
fn marks() -> Vec<Case> {
    let mark = |view: &mut View| view.channels.iter_mut().for_each(|channel| channel.marks = true);
    let z = Axis::Z;
    // 129 codes, and the window ends at two of them.
    let few = random(VoxelType::U8, [90, 70, 1], [64.0, 192.0]);
    let mut falling = Phantom::new(&recipe(VoxelType::I16, [150, 100, 1]), |at| {
        4000.0 * rough_hills(at) - 1000.0
    });
    falling.info.channels[0].scale = ValueScale::new(-0.5, 700.0).unwrap();
    let three = Recipe { channels: 3, no_data: Some(0.0), ..recipe(VoxelType::U16, [70, 50, 1]) };
    let three = Phantom::new(&three, |at| with_holes(at, 1.0 + 60_000.0 * hills(at)));
    let colour =
        Recipe { semantics: Semantics::Rgb, channels: 3, ..recipe(VoxelType::U16, [70, 50, 9]) };
    let colour = Phantom::new(&colour, |at| 65_535.0 * hills(at));
    let long = Phantom::new(&recipe(VoxelType::U8, [140, 60, 50]), |at| 250.0 * rough_hills(at));
    vec![
        Case::slice("marks-beside-the-ends", few, [80.0, 176.0], z, [44.2, 34.6, 0.0], 0.3)
            .with(nearest)
            .with(mark),
        // Averages, a negative slope, and dark and bright swapped.
        Case::slice("marks-of-averages", falling, [-500.3, 400.7], z, [74.2, 49.3, 0.0], 1.7)
            .with(mark)
            .with(|view| {
                view.channels[0].invert = true;
                view.channels[0].gamma = 1.8;
            }),
        // The second channel is outside of its window, too, but nobody asks.
        Case::slice("marks-over-channels", three, [9000.3, 51_000.7], z, [34.6, 24.7, 0.0], 0.6)
            .with(mark)
            .with(|view| view.channels[1].marks = false),
        Case::slice("marks-in-a-thick-slab", long, [105.3, 140.7], z, [70.3, 30.2, 25.0], 3.3)
            .with(mark)
            .with(|view| view.slab = Slab::of(44, Projection::Mean)),
        Case::slice("marks-in-colour", colour, [9000.3, 51_000.7], z, [34.6, 24.7, 4.0], 0.6)
            .with(mark),
    ]
}

/// Windows without width where a pixel covers several samples.
fn thresholds() -> Vec<Case> {
    let z = Axis::Z;
    // 21 codes, half of them above. Their averages are all near the threshold.
    let few = random(VoxelType::U16, [250, 190, 1], [60_990.0, 61_010.0]);
    let mut falling = Phantom::new(&recipe(VoxelType::I16, [150, 100, 1]), |at| {
        4000.0 * rough_hills(at) - 1000.0
    });
    falling.info.channels[0].scale = ValueScale::new(-0.5, 700.0).unwrap();
    let holes = Recipe { no_data: Some(0.0), ..recipe(VoxelType::U16, [150, 100, 1]) };
    let holes = Phantom::new(&holes, |at| with_holes(at, 1.0 + 60_000.0 * noise(at)));
    let floats = Phantom::new(&recipe(VoxelType::F32, [140, 60, 50]), rough_hills);
    let thick = |projection| move |view: &mut View| view.slab = Slab::of(44, projection);
    let mut thick_falling = Phantom::new(&recipe(VoxelType::I16, [140, 60, 50]), |at| {
        4000.0 * rough_hills(at) - 1000.0
    });
    thick_falling.info.channels[0].scale = ValueScale::new(-0.5, 700.0).unwrap();
    vec![
        Case::slice("threshold-reduced", few, [61_000.5; 2], z, [124.2, 94.6, 0.0], 2.6),
        Case::slice("threshold-falling", falling, [200.2; 2], z, [74.2, 49.3, 0.0], 1.7)
            .with(|view| view.channels[0].gamma = 1.8),
        Case::slice("threshold-with-holes", holes, [30_000.5; 2], z, [74.2, 49.3, 0.0], 1.7),
        Case::slice("threshold-in-a-thick-slab", floats, [0.5; 2], z, [70.3, 30.2, 25.0], 1.4)
            .with(thick(Projection::Mean)),
        Case::slice("threshold-largest", thick_falling, [250.2; 2], z, [70.3, 30.2, 25.0], 1.6)
            .with(thick(Projection::Maximum)),
    ]
}

fn holes() -> Vec<Case> {
    let size = [150, 100, 2];
    let no_data = |voxel, code| Recipe { no_data: Some(code), ..recipe(voxel, size) };
    let dark = Phantom::new(&no_data(VoxelType::U16, 0.0), |at| {
        with_holes(at, 1000.0 + 39_000.0 * rough_hills(at))
    });
    let signed = Phantom::new(&no_data(VoxelType::I16, -2000.0), |at| {
        with_holes(at, 4000.0 * rough_hills(at) - 1000.0)
    });
    let halves = Phantom::new(&recipe(VoxelType::F32, size), |at| with_holes(at, noise(at)));
    let lonely = Phantom::new(&recipe(VoxelType::F32, [30, 24, 1]), |at| {
        let is_known = at.index.x % 3 == 1 && at.index.y % 3 == 1;
        if is_known { noise(at) } else { f64::NAN }
    });
    vec![
        Case::slice("holes-enlarged", dark, [3000.3, 36_000.7], Axis::Z, [66.1, 62.4, 1.0], 0.22),
        Case::slice("holes-reduced", signed, [-700.3, 2600.7], Axis::Z, [74.2, 49.3, 0.0], 2.6),
        // Four samples in each pixel, and often exactly two of them are known.
        Case::slice("holes-reduced-by-2", halves, [0.13, 0.91], Axis::Z, [74.6, 50.3, 1.0], 2.0),
        Case::slice("lonely-samples", lonely, [-0.31, 1.13], Axis::Z, [14.7, 11.2, 0.0], 0.11),
    ]
}

/// Eight colours that differ in every component.
const COLORS: [[u8; 3]; 8] = [
    [255, 0, 0],
    [0, 255, 0],
    [40, 80, 255],
    [255, 200, 0],
    [0, 220, 230],
    [230, 0, 210],
    [255, 255, 255],
    [255, 120, 60],
];

fn channels() -> Vec<Case> {
    let many = |voxel, channels, size| Recipe { channels, ..recipe(voxel, size) };
    let two = Phantom::new(&many(VoxelType::U8, 2, [150, 100, 1]), |at| 250.0 * rough_hills(at));
    let eight = Phantom::new(&many(VoxelType::U8, 8, [70, 50, 1]), |at| 250.0 * hills(at));
    let floats = Phantom::new(&many(VoxelType::F32, 8, [70, 50, 1]), |at| hills(at) - 0.2);
    let gaps = Recipe { no_data: Some(0.0), ..many(VoxelType::U16, 4, [70, 50, 1]) };
    let gaps = Phantom::new(&gaps, |at| {
        // Channel 1 exists on the left only, and every channel has holes of its own.
        let is_gone = at.channel == 1 && at.index.x > 40;
        if is_gone { f64::NAN } else { with_holes(at, 1.0 + 60_000.0 * hills(at)) }
    });
    let color = |view: &mut View| {
        for (channel, color) in view.channels.iter_mut().zip(COLORS) {
            channel.color = ChannelColor::Solid(Rgb(color));
        }
    };
    vec![
        Case::slice("two-channels-added", two, [20.3, 215.7], Axis::Z, [64.2, 55.1, 0.0], 0.4),
        Case::slice("eight-channels-added", eight, [140.3, 262.7], Axis::Z, [34.6, 24.7, 0.0], 0.6)
            .with(color),
        Case::slice("eight-channels-larger", floats, [0.1, 0.9], Axis::Z, [34.6, 24.7, 0.0], 0.55)
            .with(color)
            .with(|view| {
                view.mixing = Mixing::Maximum;
                for (n, channel) in (0..).map(f64::from).zip(&mut view.channels) {
                    channel.window = Some(Window::new(0.05 * n, 0.55 + 0.03 * n));
                    channel.gamma = 0.6 + 0.2 * n;
                }
                view.channels[2].invert = true;
                view.channels[5].color = ChannelColor::Map(ColorMap::Magma);
            }),
        Case::slice(
            "channels-in-another-order",
            gaps,
            [3000.3, 51_000.7],
            Axis::Z,
            [34.6, 24.7, 0.0],
            0.6,
        )
        .with(color)
        .with(|view| {
            view.channels.remove(2);
            view.channels.reverse();
        }),
    ]
}

/// How samples of the finest level become pixels.
fn zooms() -> Vec<Case> {
    let bytes = |size| random(VoxelType::U8, size, [0.0, 255.0]);
    let spaced = |spacing: [f64; 3], size| {
        let mut phantom = random(VoxelType::U8, size, [0.0, 255.0]);
        phantom.info.space = Space::from_spacing(spacing.into(), None);
        phantom
    };
    let picture = Phantom::shapes(&recipe(VoxelType::U8, [900, 700, 1]));
    let (codes, window) = ([0.0, 255.0], [3.3, 211.7]);
    let size = [150, 100, 1];
    let z = Axis::Z;
    vec![
        Case::slice("full-size-nearest", bytes(size), codes, z, [70.3, 60.2, 0.0], 1.0)
            .with(nearest)
            .within(Tolerance::NONE),
        // 0.65 / 0.65 can differ from 1 after a few steps in f32.
        Case::slice("full-size", spaced([0.65; 3], size), window, z, [70.3, 60.2, 0.0], 0.65),
        // Every third row and column of pixels lies a thousandth of a sample before an edge between
        // samples, which counts as on it.
        Case::slice(
            "centres-on-edges",
            spaced([0.7; 3], size),
            codes,
            z,
            [66.499, 50.499, 0.0],
            1.4 / 3.0,
        )
        .with(nearest)
        .within(Tolerance::NONE),
        // Averages of four codes. A quarter of them lie exactly between two grey levels.
        Case::slice("average-of-2", bytes(size), codes, z, [74.6, 50.3, 0.0], 2.0),
        Case::slice("average-of-11.7", picture, window, z, [450.3, 350.2, 0.0], 11.7),
        Case::slice(
            "flat-pixels",
            spaced([1.0, 4.3, 1.0], size),
            window,
            z,
            [74.6, 40.3, 0.0],
            2.2,
        ),
        Case::slice(
            "flat-pixels-nearest",
            spaced([1.0, 4.3, 1.0], size),
            window,
            z,
            [74.6, 40.3, 0.0],
            2.2,
        )
        .with(nearest),
        Case::slice(
            "one-sample-wide",
            spaced([7.0, 1.0, 1.0], [1, 40, 3]),
            window,
            z,
            [0.0, 19.1, 1.0],
            0.21,
        ),
    ]
}

/// Coarser levels. Each scene is as wide as the level it is made for needs. A level that leaves out
/// slices is only shown if a pixel is more than four samples wide.
fn levels() -> Vec<Case> {
    let with_levels = |voxel, size, factors: &[[u32; 3]], coarser| {
        let factors = factors.iter().map(|factor| UVec3::from(*factor)).collect();
        Recipe { factors, coarser, ..recipe(voxel, size) }
    };
    let (reduce, stride) = (Coarser::Reduce, Coarser::Stride);
    let bytes = |recipe| Phantom::new(&recipe, |at| 255.0 * noise(at));
    let halves = bytes(with_levels(VoxelType::U8, [260, 200, 1], &[[2, 2, 1]], reduce));
    let deep = with_levels(VoxelType::U16, [420, 310, 5], &[[4, 4, 2]], reduce);
    let deep = Phantom::new(&deep, |at| 40_000.0 * rough_hills(at));
    let eighths = &[[2, 2, 1], [4, 4, 1], [8, 8, 1]];
    let eighths = Phantom::shapes(&with_levels(VoxelType::F32, [420, 330, 1], eighths, reduce));
    let seconds = bytes(with_levels(VoxelType::U8, [340, 260, 5], &[[2; 3]], stride));
    let mut thirds = bytes(with_levels(VoxelType::U8, [301, 221, 1], &[[3, 3, 1]], stride));
    thirds.info.space = Space::from_spacing(DVec3::splat(0.1), None);
    let odd = bytes(with_levels(VoxelType::U8, [205, 157, 1], &[[4, 4, 1]], reduce));
    // It starts at sample 20, takes steps of 1.6 and ends before the data does.
    let mut cropped = bytes(with_levels(VoxelType::U8, [200, 151, 1], &[[2, 2, 1]], stride));
    let part = &mut cropped.info.levels[1].geometry;
    (part.scale, part.offset) = (DVec3::new(1.6, 1.6, 1.0), DVec3::new(20.3, 14.9, 0.0));
    let ninths = with_levels(VoxelType::I16, [310, 241, 1], &[[3, 3, 1], [9, 9, 1]], reduce);
    let ninths = Phantom::new(&ninths, |at| 4000.0 * noise(at) - 1000.0);
    let window = [3.3, 211.7];
    let z = Axis::Z;
    vec![
        Case::slice("level-1-at-full-size", halves, [0.0, 255.0], z, [131.3, 99.6, 0.0], 2.0)
            .with(nearest)
            .within(Tolerance::NONE),
        Case::slice("level-1-reduced", deep, [3000.3, 33_000.7], z, [211.3, 154.6, 3.0], 5.2),
        Case::slice("level-2-reduced", eighths, [-0.93, 2.41], z, [210.3, 164.6, 0.0], 5.3),
        // Slice 3 is as far from the second slice of the level as from the third. The last
        // column of pixels lies beyond the last sample of the level, but in the data.
        Case::slice("every-second-sample", seconds, window, z, [169.4, 130.3, 3.0], 4.3),
        // A pixel is one sample of the level, but 0.1 * 3.0 / 0.1 / 3.0 is a little more than 1.
        Case::slice(
            "every-third-sample-nearest",
            thirds,
            [0.0, 255.0],
            z,
            [150.7, 110.4, 0.0],
            0.1 * 3.0,
        )
        .with(nearest)
        .within(Tolerance::NONE),
        // The last samples of the level cover 1 of 4 rows and columns.
        Case::slice("partly-filled-last-samples", odd, window, z, [102.2, 78.1, 0.0], 4.4)
            .on(64, 64, 1.0),
        Case::slice("levels-of-3", ninths, [-700.3, 2600.7], z, [154.8, 120.2, 0.0], 3.9),
        // Around the level, its outermost samples go on to the end of the data.
        Case::slice("cropped-level", cropped, window, z, [99.2, 75.4, 0.0], 2.3),
    ]
}

/// A noisy head, stored with these axes. The middle of the data is the origin.
fn patient(size: [u32; 3], axes: DMat3, factors: &[[u32; 3]]) -> Phantom {
    let size = UVec3::from(size);
    let middle = (size.as_dvec3() - 1.0) / 2.0;
    let index_to_world = DAffine3::from_mat3_translation(axes, axes * -middle);
    let space = Space { index_to_world, unit: None, frame: SpaceFrame::Patient };
    let corner = (axes.x_axis * middle.x).abs()
        + (axes.y_axis * middle.y).abs()
        + (axes.z_axis * middle.z).abs();
    let factors = factors.iter().map(|factor| UVec3::from(*factor)).collect();
    let recipe = Recipe { space, factors, ..recipe(VoxelType::U8, size.to_array()) };
    Phantom::new(&recipe, |at| {
        let place = index_to_world.transform_point3(at.index.as_dvec3()) / corner;
        210.0 * head(place) + 40.0 * noise(at)
    })
}

fn looks() -> Vec<Case> {
    let letters = |size, code: fn(At) -> f64| {
        let space = Space::from_spacing(DVec3::new(0.8, 0.7, 1.3), None);
        Phantom::new(&Recipe { space, ..recipe(VoxelType::U8, size) }, move |at| 255.0 * code(at))
    };
    let across_x = letters([5, 60, 34], |at| letter(at.unit.y, at.unit.z));
    let across_y = letters([56, 5, 34], |at| letter(at.unit.x, at.unit.z));
    let whole = |axes| patient([40, 44, 34], axes, &[]);
    let upright = DMat3::from_diagonal(DVec3::new(1.1, 1.0, 1.3));
    // Thick slices from the front and from the side. The coarser level has half of them, and a
    // quarter of the rows.
    let from_the_front = DMat3::from_diagonal(DVec3::new(0.37, 4.5, 1.13));
    let from_the_front = patient([320, 20, 80], from_the_front, &[[4, 2, 1]]);
    let from_the_side = DMat3::from_diagonal(DVec3::new(4.5, 0.37, 1.13));
    let from_the_side = patient([20, 320, 80], from_the_side, &[[2, 4, 1]]);
    // Rows run to the feet, columns to the front, and slices to the left.
    let sideways = DMat3::from_cols(
        DVec3::new(0.0, 0.0, -1.1),
        DVec3::new(0.0, 1.0, 0.0),
        DVec3::new(-1.3, 0.0, 0.0),
    );
    let oblique = DMat3::from_axis_angle(DVec3::new(0.6, 0.0, 0.8), 0.4) * upright;
    let turned = |convention| move |view: &mut View| view.convention = convention;
    let (window, middle) = ([5.3, 262.1], [19.6, 21.7, 17.0]);
    let (left, right) = (Convention::Neurological, Convention::Radiological);
    let mut far = Phantom::shapes(&recipe(VoxelType::U16, [90, 70, 3]));
    far.info.space.index_to_world = DAffine3::from_mat3_translation(
        DMat3::from_axis_angle(DVec3::new(0.0, 0.6, 0.8), 1.1),
        DVec3::new(1e6, -3e6, 5e5),
    );
    vec![
        Case::slice("look-along-x", across_x, window, Axis::X, [2.0, 29.2, 16.7], 0.65),
        Case::slice("look-along-y", across_y, window, Axis::Y, [27.3, 2.0, 16.7], 0.65),
        Case::slice("axial-neurological", whole(upright), window, Axis::Z, middle, 0.65)
            .with(turned(left)),
        // Mirrored in both directions.
        Case::slice(
            "coronal-radiological",
            from_the_front,
            window,
            Axis::Y,
            [159.6, 10.0, 39.2],
            1.7,
        )
        .with(turned(right)),
        Case::slice("sagittal-radiological", whole(upright), window, Axis::X, middle, 0.65)
            .with(turned(right)),
        Case::slice("sagittal-as-stored", from_the_side, window, Axis::X, [10.0, 159.6, 39.2], 1.7)
            .with(turned(Convention::AsStored)),
        Case::slice(
            "sideways-coronal-neurological",
            whole(sideways),
            window,
            Axis::Y,
            middle,
            0.65,
        )
        .with(turned(left)),
        Case::slice("oblique-axial-radiological", whole(oblique), window, Axis::Z, middle, 0.65)
            .with(turned(right)),
        Case::slice("far-from-the-origin", far, [500.3, 38_000.7], Axis::Z, [44.2, 34.8, 1.0], 0.9),
    ]
}

fn edges() -> Vec<Case> {
    let bytes = |size| random(VoxelType::U8, size, [0.0, 255.0]);
    let mut small = bytes([30, 24, 1]);
    small.info.space = Space::from_spacing(DVec3::splat(0.7), None);
    let window = [3.3, 211.7];
    vec![
        Case::slice(
            "corner-of-the-data",
            bytes([150, 100, 2]),
            window,
            Axis::Z,
            [-4.2, 91.1, 1.0],
            0.5,
        ),
        // A pixel is ¾ of a sample. The first and the last row and column of the data have
        // their outer edges exactly under pixel centres, up to rounding errors.
        Case::slice(
            "centres-on-outer-edges",
            small,
            [0.0, 255.0],
            Axis::Z,
            [14.875, 11.125, 0.0],
            0.525,
        )
        .with(nearest)
        .within(Tolerance::NONE),
        Case::slice(
            "end-of-a-long-strip",
            bytes([40_000, 24, 1]),
            window,
            Axis::Z,
            [39_984.3, 11.2, 0.0],
            0.5,
        ),
    ]
}

fn slabs() -> Vec<Case> {
    let slab = |slices, projection| move |view: &mut View| view.slab = Slab::of(slices, projection);
    let size = [90, 70, 20];
    let center = |z| [44.3, 34.2, z];
    let two = Recipe { channels: 2, no_data: Some(0.0), ..recipe(VoxelType::U16, size) };
    let two = Phantom::new(&two, |at| with_holes(at, 1000.0 + 39_000.0 * rough_hills(at)));
    let mut signed = Phantom::shapes(&recipe(VoxelType::I16, size));
    signed.info.channels[0].scale = ValueScale::new(-1.0, 2000.0).unwrap();
    let floats = Phantom::new(&recipe(VoxelType::F32, size), |at| with_holes(at, rough_hills(at)));
    let mut falling =
        Phantom::new(&Recipe { no_data: Some(-1000.0), ..recipe(VoxelType::I16, size) }, |at| {
            with_holes(at, 900.0 * noise(at))
        });
    falling.info.channels[0].scale = ValueScale::new(-2.0, 300.0).unwrap();
    let halves = Recipe {
        factors: vec![UVec3::new(4, 4, 2)],
        coarser: Coarser::Reduce,
        ..recipe(VoxelType::U8, [260, 190, 13])
    };
    let halves = Phantom::shapes(&halves);
    // As after rounding in a file: coarse slices are a billionth of a slice beside their place.
    let mut rounded = halves.clone();
    rounded.info.levels[1].geometry.offset.z += 1e-9;
    // The level keeps every fourth column, every second row and all slices, which are thick.
    let seconds = Recipe {
        factors: vec![UVec3::new(4, 2, 1)],
        coarser: Coarser::Stride,
        space: Space::from_spacing(DVec3::new(1.0, 1.0, 4.1), None),
        ..recipe(VoxelType::U8, [300, 24, 60])
    };
    let seconds = Phantom::shapes(&seconds);
    let long = Phantom::new(&recipe(VoxelType::U8, [140, 60, 50]), |at| 250.0 * rough_hills(at));
    let z = Axis::Z;
    vec![
        Case::slice("slab-maximum-of-6", two, [700.3, 39_000.7], z, center(10.4), 0.8)
            .with(slab(6, Projection::Maximum)),
        Case::slice(
            "slab-minimum-of-5-at-the-start",
            signed,
            [-900.3, 3050.7],
            z,
            center(1.0),
            0.8,
        )
        .with(slab(5, Projection::Minimum)),
        Case::slice("slab-mean-of-8-at-the-end", floats, [0.07, 0.91], z, center(17.7), 0.6)
            .with(slab(8, Projection::Mean)),
        Case::slice(
            "slab-maximum-of-a-negative-slope",
            falling,
            [-900.3, 280.7],
            z,
            center(8.5),
            0.45,
        )
        .with(slab(4, Projection::Maximum)),
        // Half of a coarse slice, all of the next one, and the half of the last one that is in
        // the data.
        Case::slice(
            "slab-mean-of-coarse-slices",
            halves,
            [3.3, 211.7],
            z,
            [129.2, 94.1, 11.0],
            4.7,
        )
        .with(slab(5, Projection::Mean)),
        // Exactly two coarse slices. Two others are only touched.
        Case::slice(
            "slab-maximum-of-whole-coarse-slices",
            rounded,
            [3.3, 211.7],
            z,
            [129.2, 94.1, 5.0],
            4.4,
        )
        .with(slab(4, Projection::Maximum)),
        // Three quarters of a coarse slice, all of the next one and a quarter of the last.
        Case::slice(
            "slab-minimum-of-every-second-slice",
            seconds,
            [3.3, 211.7],
            Axis::Y,
            [149.2, 11.0, 29.3],
            4.4,
        )
        .with(slab(4, Projection::Minimum)),
        Case::slice(
            "slab-of-the-whole-stack",
            long,
            [60.3, 190.7],
            Axis::X,
            [71.0, 29.2, 24.7],
            0.7,
        )
        .with(slab(1000, Projection::Mean)),
    ]
}

fn labels() -> Vec<Case> {
    let labels = |voxel, size| Recipe { semantics: Semantics::Labels, ..recipe(voxel, size) };
    // Numbers that an f32 cannot hold.
    let large = Phantom::new(&labels(VoxelType::U32, [70, 50, 3]), |at| match cell(at, 6.0) {
        0 => 0.0,
        n => 16_777_216.0 + f64::from(n),
    });
    // Label 0 is also the code for no data. Then it is not black but missing.
    let two = Recipe { channels: 2, no_data: Some(0.0), ..labels(VoxelType::U16, [160, 120, 1]) };
    let two = Phantom::new(&two, |at| f64::from(cell(at, 9.0) * (100 - 90 * at.channel)));
    let bytes = Recipe { no_data: Some(255.0), ..labels(VoxelType::U8, [70, 50, 1]) };
    let bytes = Phantom::new(&bytes, |at| with_holes(at, f64::from(cell(at, 6.0) % 250)));
    // A file with this code has signed numbers. Bricks have the same bits without a sign.
    let signed = Recipe { no_data: Some(-9999.0), ..labels(VoxelType::U32, [70, 50, 1]) };
    let signed = Phantom::new(&signed, |at| with_holes(at, f64::from(cell(at, 6.0))));
    let factors = vec![UVec3::new(2, 2, 1)];
    // In level 1 the last 44 columns are a brick of their own, with a single label.
    let below = Recipe { factors, ..labels(VoxelType::I16, [600, 200, 1]) };
    let below = Phantom::new(&below, |at| match at.index.x {
        512.. => -7.0,
        _ => -f64::from(cell(at, 8.0)),
    });
    let codes = [0.0, 1.0];
    let exact = |case: Case| case.within(Tolerance::NONE);
    vec![
        // Slabs do not apply to labels.
        exact(Case::slice("labels-u32", large, codes, Axis::Z, [34.2, 24.7, 1.0], 0.41))
            .with(|view| view.slab = Slab::of(3, Projection::Maximum)),
        // Only the first channel in the view is shown.
        exact(Case::slice("labels-u16-reduced", two, codes, Axis::Z, [79.7, 59.2, 0.0], 2.7))
            .with(|view| view.channels.reverse()),
        exact(Case::slice("labels-u8-missing", bytes, codes, Axis::Z, [34.2, 24.7, 0.0], 0.63)),
        exact(Case::slice("labels-u32-missing", signed, codes, Axis::Z, [34.2, 24.7, 0.0], 0.63)),
        exact(Case::slice("labels-below-0", below, codes, Axis::Z, [515.7, 98.2, 0.0], 2.6)),
    ]
}

fn colour_pictures() -> Vec<Case> {
    let picture = |voxel, channels, size| Recipe {
        semantics: Semantics::Rgb,
        channels,
        ..recipe(voxel, size)
    };
    let bytes = Phantom::new(&picture(VoxelType::U8, 3, [70, 50, 1]), |at| 255.0 * rough_hills(at));
    // The fourth channel is opacity in some files. It is not shown.
    let words = Phantom::new(&picture(VoxelType::U16, 4, [150, 110, 5]), |at| {
        if at.channel == 3 { 65_535.0 * noise(at) } else { 65_535.0 * hills(at) }
    });
    let floats = Phantom::new(&picture(VoxelType::F32, 3, [70, 50, 1]), |at| {
        with_holes(at, 1.7 * hills(at) - 0.3)
    });
    let window = [0.0, 1.0];
    // What a camera with fewer than 16 bits would fill.
    let some = [900.3, 41_000.7];
    vec![
        Case::slice("rgb-u8", bytes, window, Axis::Z, [34.2, 24.7, 0.0], 0.43),
        Case::slice("rgba-u16-slab-reduced", words, some, Axis::Z, [74.6, 54.3, 2.0], 1.9)
            .with(|view| view.slab = Slab::of(3, Projection::Maximum)),
        Case::slice("rgb-f32-beyond-its-range", floats, window, Axis::Z, [34.2, 24.7, 0.0], 0.43)
            .with(nearest),
    ]
}

fn screens() -> Vec<Case> {
    let film = Recipe { times: 3, ..recipe(VoxelType::U8, [70, 50, 2]) };
    let film = Phantom::new(&film, |at| 250.0 * rough_hills(at));
    let large = Phantom::shapes(&recipe(VoxelType::U16, [200, 150, 1]));
    vec![
        Case::slice("second-time-1.5-pixels", film, [20.3, 231.7], Axis::Z, [34.2, 24.7, 1.0], 0.9)
            .on(96, 72, 1.5)
            .with(|view| view.time = 1),
        Case::slice("reduced-2-pixels", large, [500.3, 38_000.7], Axis::Z, [99.2, 74.7, 0.0], 3.1)
            .on(112, 80, 2.0),
    ]
}

/// Slices across images, each of which is a chunk, from the chunks that are there for them.
fn flat_chunks() -> Vec<Case> {
    let stack = |size: [u32; 3], across| {
        let chunk = UVec3::new(size[0], size[1], 1);
        let recipe = Recipe { chunk, across, ..recipe(VoxelType::U16, size) };
        Phantom::new(&recipe, |at| 60_000.0 * rough_hills(at))
    };
    let across_x = stack([20, 100, 75], [Some(UVec3::new(8, 64, 64)), None, None]);
    let across_y = stack([100, 20, 75], [None, Some(UVec3::new(64, 8, 64)), None]);
    let window = [9000.3, 51_000.7];
    vec![
        Case::slice("flat-chunks-along-x", across_x, window, Axis::X, [13.0, 52.3, 40.2], 0.9),
        // Three slices that are not all in one chunk.
        Case::slice("flat-chunks-along-y", across_y, window, Axis::Y, [55.7, 8.0, 41.3], 0.8)
            .with(|view| view.slab = Slab::of(3, Projection::Maximum)),
    ]
}
