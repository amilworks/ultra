//! Volumes whose pixels were worked out by hand, one test or more for every rule in
//! `docs/picture.md`.

mod common;

use std::f64::consts::{FRAC_PI_4, FRAC_PI_6, LN_2, PI};

use common::{At, Data, PLAIN, color, grey, row};
use lens_core::{
    Axis, Semantics, Space, SpaceFrame, ValueScale, VoxelType, Window,
    camera::{Extent, PlaneCamera, Viewpoint, VolumeCamera},
    color::{Rgb, label_color},
    glam::{DAffine3, DMat3, DQuat, DVec2, DVec3},
    picture::Picture,
    view::{
        Camera, ChannelColor, Interpolation, Mixing, Projection, Slab, View, VolumeMode,
        VolumeStyle,
    },
};
use lens_testkit::{BACKGROUND, PENDING, Tolerance, assert_matches, view};

/// The colours of the labels 1 and 2.
const ONE: [u8; 3] = [255, 75, 60];
const TWO: [u8; 3] = [0, 255, 255];

const MODES: [VolumeMode; 4] =
    [VolumeMode::Maximum, VolumeMode::Mean, VolumeMode::Composite, VolumeMode::Surface];

/// Looks along z, with x to the right and y down.
fn front(center: [f64; 3], scale: f64) -> VolumeCamera {
    VolumeCamera {
        orientation: DQuat::IDENTITY,
        center: DVec3::from(center),
        scale,
        field_of_view: None,
    }
}

/// The same camera turned around y: it looks along `(sin angle, 0, cos angle)`.
fn turned(camera: VolumeCamera, angle: f64) -> VolumeCamera {
    VolumeCamera { orientation: DQuat::from_rotation_y(angle), ..camera }
}

/// The vector of length 1 in a direction.
fn unit(direction: [f64; 3]) -> DVec3 {
    let direction = DVec3::from(direction);
    direction / direction.length()
}

/// A camera for one pixel whose eye is here and that looks along z.
fn eye([x, y, z]: [f64; 3]) -> VolumeCamera {
    // The eye is half the height of the picture away from the centre of the view.
    VolumeCamera { field_of_view: Some(90.0), ..front([x, y, z + 0.5], 1.0) }
}

/// Another style, but read as before.
fn with(view: &View, style: VolumeStyle) -> View {
    let interpolation = view.volume.interpolation;
    View { volume: VolumeStyle { interpolation, ..style }, ..view.clone() }
}

fn nearest(view: &View) -> View {
    let interpolation = Interpolation::Nearest;
    View { interpolation, volume: VolumeStyle { interpolation, ..view.volume }, ..view.clone() }
}

/// What makes a composite opaque at the first plane, and does not change its colour.
fn solid() -> VolumeStyle {
    VolumeStyle {
        mode: VolumeMode::Composite,
        density: 1000.0,
        floor: 0.0,
        lighting: 0.0,
        ..VolumeStyle::default()
    }
}

/// A single pixel.
fn pixel<F: Fn(At) -> f64>(data: &Data<F>, view: &View, camera: VolumeCamera) -> [u8; 3] {
    color(&data.draw(view, Camera::Volume(camera), [1, 1], 0), 0, 0)
}

/// Any whole numbers from 0 to 250.
fn noise(at: At) -> f64 {
    let At { x, y, z, channel, .. } = at;
    f64::from((x * 37 + y * 101 + z * 59 + x * y * 7 + y * z * 13 + channel * 83) % 251)
}

fn background_with(opacity: f64, color: [f64; 3]) -> [f64; 3] {
    let behind = BACKGROUND.0.map(f64::from);
    [0, 1, 2].map(|i| opacity * color[i] + (1.0 - opacity) * behind[i])
}

// Step 1: the box.

/// 0.3 of 16 slices are 4.8 and 0.72 of them are 11.52: slices 5 to 11 stay.
#[test]
fn a_clip_box_consists_of_whole_slices() {
    let data = Data::new([16, 1, 1], |at| f64::from(at.x));
    let mut view = nearest(&view(&data.info, PLAIN));
    let mut visible = |from, to| {
        view.volume.clip[0] = [from, to];
        let picture = data.draw(&view, Camera::Volume(front([7.5, 0.0, 0.0], 1.0)), [16, 1], 0);
        row(&picture, 0).into_iter().flatten().collect::<Vec<_>>()
    };
    assert_eq!(visible(0.3, 0.72), [5, 6, 7, 8, 9, 10, 11]);
    // At least one stays, and it is the first one inside the lower end.
    assert_eq!(visible(0.5, 0.5), [8]);
    assert_eq!(visible(0.75, 0.25), [12]);
    assert_eq!(visible(0.0, 0.0), [0]);
    assert_eq!(visible(1.0, 1.0), [15]);
}

/// The samples that are cut away are white. No average, no plane and no gradient sees them.
#[test]
fn nothing_that_was_cut_away_shines_through() {
    let data = Data::new([8, 1, 8], |at| if at.x < 4 || at.z < 4 { 255.0 } else { 100.0 });
    let plain = view(&data.info, PLAIN);
    for mode in MODES {
        let clip = [[0.5, 1.0], [0.0, 1.0], [0.5, 1.0]];
        let style =
            VolumeStyle { mode, clip, lighting: 1.0, cut_faces: false, surface: 0.3, ..solid() };
        let camera = Camera::Volume(front([4.0, 0.0, 0.0], 0.25));
        let picture = data.draw(&with(&plain, style), camera, [8, 1], 0);
        // The pixels are ¼ of a sample apart, and the cut is at 3½.
        let expected = [vec![None; 2], vec![Some(100); 6]].concat();
        assert_eq!(row(&picture, 0), expected, "{mode:?}");
    }
}

/// Coarse samples of 2 and of 4 slices. The cut before slice 3 leaves half of the second
/// one, and a quarter of the first one.
#[test]
fn a_cut_leaves_a_part_of_a_coarse_sample() {
    let data = Data::new([1, 1, 8], |at| match (at.level, at.z) {
        (1, z) => [200.0, 40.0, 80.0, 120.0][z as usize],
        (_, z) => [200.0, 40.0][z as usize],
    });
    let data = data.with_averages([1, 1, 2]).with_averages([1, 1, 4]);
    let mut view = view(&data.info, PLAIN);
    view.volume = VolumeStyle { mode: VolumeMode::Mean, ..VolumeStyle::default() };
    view.volume.clip[2] = [0.375, 1.0];
    let shown = |view: &View, level| {
        let camera = Camera::Volume(front([0.0; 3], 1.0));
        grey(&data.draw(view, camera, [1, 1], level), 0, 0)
    };
    assert_eq!(shown(&view, 1), Some(88), "(40 / 2 + 80 + 120) / 2½");
    // The centre of the first sample lies outside of the box.
    assert_eq!(shown(&view, 2), Some(72), "(200 / 4 + 40) / 1¼");
    view.volume.mode = VolumeMode::Maximum;
    assert_eq!(shown(&view, 1), Some(120));
}

/// A level with planes 2, 4 and 6 of 9 has no sample at the ends of the data.
#[test]
fn a_box_without_a_sample_shows_the_nearest_one() {
    let data = Data::new([1, 1, 9], |at| f64::from(at.z + 1) * 50.0).with_level(
        [1, 1, 3],
        [1.0, 1.0, 2.0],
        [0.0, 0.0, 2.0],
    );
    let mut view = view(&data.info, PLAIN);
    let mut shown = |clip| {
        view.volume.clip[2] = clip;
        let camera = Camera::Volume(front([0.0; 3], 1.0));
        grey(&data.draw(&view, camera, [1, 1], 1), 0, 0)
    };
    assert_eq!(shown([0.0, 0.0]), Some(50));
    assert_eq!(shown([1.0, 1.0]), Some(150));
}

// Step 2: the segment.

#[test]
fn from_inside_only_what_lies_ahead_is_seen() {
    let codes = [250.0, 240.0, 230.0, 220.0, 250.0, 100.0, 50.0, 60.0];
    let data = Data::new([1, 1, 8], |at| codes[at.z as usize]);
    let view = view(&data.info, PLAIN);
    // The cell around plane 5 ends at 5¼. As long as a part of it is ahead, it counts.
    assert_eq!(pixel(&data, &view, eye([0.0, 0.0, 5.2])), [100; 3]);
    assert_eq!(pixel(&data, &view, eye([0.0, 0.0, 5.26])), [75; 3], "half way to slice 6");
    assert_eq!(pixel(&data, &view, eye([0.0, 0.0, 9.0])), BACKGROUND.0);
}

/// The scale of a camera has no limits. With a very small one the eye is in the centre of the view.
/// Here that is the origin of the world, 5.2 slices into the data.
#[test]
fn an_eye_sees_the_same_however_near_it_looks() {
    let index_to_world = DAffine3::from_translation(DVec3::new(-1.0, 0.0, -5.2));
    let codes = [250.0, 240.0, 230.0, 220.0, 250.0, 100.0, 50.0, 60.0];
    let mut data = Data::new([3, 1, 8], |at| codes[at.z as usize] - f64::from(at.x));
    data.info.space.index_to_world = index_to_world;
    let mut labels = Data::new([3, 1, 8], |at| if at.z < 6 { 0.0 } else { 1.0 }).labels();
    labels.info.space.index_to_world = index_to_world;
    let plain = view(&data.info, PLAIN);
    let far = eye([0.0; 3]);
    for scale in [1e-200, 1e-307] {
        let near = VolumeCamera { scale, center: DVec3::ZERO, ..far };
        for mode in MODES {
            let style = VolumeStyle { mode, surface: 0.2, density: 1.0, lighting: 1.0, ..solid() };
            let view = with(&plain, style);
            let expected = pixel(&data, &view, far);
            assert_ne!(expected, BACKGROUND.0, "{mode:?}");
            assert_eq!(pixel(&data, &view, near), expected, "{mode:?}, {scale:e}");
        }
        assert_eq!(pixel(&labels, &plain, near), ONE, "{scale:e}");
    }
}

/// Numbers that are none must not end up as sample 0.
#[test]
fn a_camera_that_is_nowhere_sees_nothing() {
    let data = Data::new([1, 1, 8], |_| 200.0);
    let plain = nearest(&view(&data.info, PLAIN));
    let here = eye([0.0; 3]);
    let places =
        [f64::NAN, f64::INFINITY].map(|z| VolumeCamera { center: DVec3::new(0.0, 0.0, z), ..here });
    let scales = [f64::NAN, f64::INFINITY, 0.0].map(|scale| VolumeCamera { scale, ..here });
    for (camera, mode) in places.into_iter().chain(scales).flat_map(|c| MODES.map(|m| (c, m))) {
        let view = with(&plain, VolumeStyle { mode, ..solid() });
        assert_eq!(pixel(&data, &view, camera), BACKGROUND.0, "{mode:?}: {camera:?}");
    }
}

#[test]
fn a_camera_without_a_scale_sees_nothing() {
    let data = Data::new([5, 5, 5], |_| 200.0);
    let plain = view(&data.info, PLAIN);
    let middle = DVec3::splat(2.0);
    let slice = |scale| Camera::Plane(PlaneCamera { normal: Axis::Z, center: middle, scale });
    let cameras: [&dyn Fn(f64) -> Camera; 3] =
        [&slice, &|scale| Camera::Volume(front([2.0; 3], scale)), &|scale| {
            Camera::Volume(VolumeCamera { scale, ..eye([2.0, 2.0, 0.0]) })
        }];
    for camera in cameras {
        let draw = |scale| color(&data.draw(&plain, camera(scale), [1, 1], 0), 0, 0);
        assert_ne!(draw(1.0), BACKGROUND.0);
        for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(draw(scale), BACKGROUND.0, "{:?}", camera(scale));
        }
    }
}

/// Rays that run along the outer edges of the data and along the edges between samples.
/// Spacings that binary numbers cannot hold make rounding errors of either sign.
#[test]
fn rays_along_an_edge_belong_to_the_upper_sample() {
    for spacing in [1.0, 0.1, 0.3, 0.7, 1.1, 13.7] {
        let data = Data::new([6, 1, 3], |at| f64::from(at.x + 1) * 10.0)
            .with_spacing([spacing, 1e3, spacing]);
        let view = nearest(&view(&data.info, PLAIN));
        let draw = |camera, width| row(&data.draw(&view, Camera::Volume(camera), [width, 1], 0), 0);
        // Two thirds of a sample per pixel: every third centre is on an edge.
        let camera = front([2.5 * spacing, 0.0, 0.0], spacing * 2.0 / 3.0);
        let edges = [10, 20, 20, 30, 40, 40, 50, 60, 60].map(Some);
        assert_eq!(draw(camera, 9), edges, "{spacing}");
        let behind = [60, 60, 50, 40, 40, 30, 20, 20, 10].map(Some);
        assert_eq!(draw(turned(camera, PI), 9), behind, "{spacing}");
        // Three quarters of a sample per pixel: the second centre is on the left edge of the
        // data, the tenth on the right edge.
        let camera = front([2.5 * spacing, 0.0, 0.0], spacing * 0.75);
        let outer = [None, Some(10), Some(10), Some(20), Some(30), Some(40), Some(40)];
        let outer = [&outer[..], &[Some(50), Some(60), None, None]].concat();
        assert_eq!(draw(camera, 11), outer, "{spacing}");
    }
}

// Step 3: planes.

/// The distance of a ray inside a box, both in the world. `direction` has length 1.
fn chord(origin: DVec3, direction: DVec3, low: DVec3, high: DVec3) -> f64 {
    let (a, b) = ((low - origin) / direction, (high - origin) / direction);
    a.max(b).min_element() - a.min(b).max_element()
}

/// The law of Beer and Lambert: a uniform block is as opaque as it is thick, from every
/// side, at every level and behind every cut. Contract C54: distances are those of the
/// world.
#[test]
fn uniform_matter_is_as_opaque_as_it_is_thick() {
    let spacing = DVec3::new(2.0, 2.0, 3.0);
    let size = DVec3::new(25.0, 21.0, 18.0);
    let data = Data::new([25, 21, 18], |_| 255.0)
        .with_averages([2, 2, 1])
        .with_averages([3, 3, 2])
        .with_spacing(spacing.into());
    let mut view = view(&data.info, PLAIN);
    view.volume = VolumeStyle { density: 0.03, floor: 0.4, cut_faces: false, ..solid() };
    // A pixel is narrower than the finest samples, so it has one ray.
    let camera = front([24.0, 20.0, 25.5], 1.9);
    let orientations = [
        DQuat::IDENTITY,
        DQuat::from_rotation_y(0.3),
        DQuat::from_rotation_y(1.4),
        DQuat::from_rotation_y(2.0) * DQuat::from_rotation_x(0.8),
        DQuat::from_rotation_z(0.5) * DQuat::from_rotation_x(-2.2),
    ];
    for (i, orientation) in orientations.into_iter().enumerate() {
        for (clip, cut) in [([0.0, 1.0], (0.0, 21.0)), ([0.25, 0.7], (5.0, 15.0))] {
            view.volume.clip[1] = clip;
            let low = (DVec3::new(0.0, cut.0, 0.0) - 0.5) * spacing;
            let high = (DVec3::new(size.x, cut.1, size.z) - 0.5) * spacing;
            let camera = VolumeCamera { orientation, ..camera };
            let [right, down, forward] = [DVec3::X, DVec3::Y, DVec3::Z].map(|a| orientation * a);
            for level in 0..3 {
                let picture = data.draw(&view, Camera::Volume(camera), [32, 32], level);
                for (x, y) in (0..32).flat_map(|y| (0..32).map(move |x| (x, y))) {
                    let (across, along) = (f64::from(x) - 15.5, f64::from(y) - 15.5);
                    let origin = camera.center + (right * across + down * along) * 1.9;
                    let thickness = chord(origin, forward, low, high).max(0.0);
                    // The finest samples are 2 apart.
                    let opacity = 1.0 - (-0.03 * thickness / 2.0).exp();
                    let expected = background_with(opacity, [255.0; 3]);
                    for (found, expected) in color(&picture, x, y).into_iter().zip(expected) {
                        let error = (f64::from(found) - expected).abs();
                        assert!(
                            error < 0.7,
                            "({x}, {y}), view {i}, cut {clip:?}, level {level}: \
                             {found}, not {expected}"
                        );
                    }
                }
            }
        }
    }
}

/// Ten slices, 2 apart, with one tenth per unit.
#[test]
fn opacity_can_be_worked_out_on_paper() {
    let data = Data::new([1, 1, 10], |_| 255.0).with_spacing([1.0, 1.0, 2.0]);
    let mut view = view(&data.info, PLAIN);
    view.volume = VolumeStyle { density: 0.1, ..solid() };
    // 1 - e⁻² = 0.8647 of white, the rest is background.
    assert_eq!(pixel(&data, &view, front([0.0; 3], 1.0)), [222, 223, 225]);
    let data = Data::new([1, 1, 1], |_| 255.0);
    view.volume.density = LN_2;
    assert_eq!(pixel(&data, &view, front([0.0; 3], 1.0)), [132, 136, 144], "one half");
}

/// Ten slices from an eye before them. The outer rays go 2 to the side for each 1 ahead, so there
/// is √5 times as much matter on them.
#[test]
fn matter_is_thicker_on_the_outer_rays_of_a_perspective_view() {
    let data = Data::new([45, 1, 10], |_| 255.0);
    let view = with(&view(&data.info, PLAIN), VolumeStyle { density: 0.05, ..solid() });
    let picture = data.draw(&view, Camera::Volume(eye([22.0, 0.0, -1.0])), [3, 1], 0);
    // 1 - exp(-0.5) = 0.3935 of white, and 1 - exp(-1.118) = 0.6731. The rest is background.
    let (middle, outer) = ([106, 111, 120], [175, 177, 182]);
    assert_eq!([0, 1, 2].map(|x| color(&picture, x, 0)), [outer, middle, outer]);
}

/// 200 in every second layer across an axis, and 100 in the others.
fn layers(axis: Axis) -> impl Fn(At) -> f64 {
    move |at| if at.along(axis) % 2 == 1 { 200.0 } else { 100.0 }
}

/// Codes alternate from layer to layer. Only planes that lie on the layers find 200. Across any
/// other axis they miss them by 1/12 of a sample or more.
#[test]
fn planes_lie_on_the_layers_of_the_main_axis() {
    let cases = [
        ([1.0, 1.0, 0.3], 1.0, Axis::X, Axis::Y),
        ([1.0, 1.0005, 0.3], 1.0, Axis::X, Axis::Y),
        ([1.0, 1.002, 0.3], 1.0, Axis::Y, Axis::X),
        ([0.3, 1.0, -1.0], 1.0, Axis::Y, Axis::Z),
        ([0.3, -1.0, 1.002], 1.0, Axis::Z, Axis::Y),
        // z is faster than x, but has to beat y.
        ([1.0, 1.0015, 1.002], 1.0, Axis::Y, Axis::Z),
        // y did not take the place of x, so z has to beat x.
        ([1.0, 1.0008, 1.0012], 1.0, Axis::Z, Axis::X),
        // Slices 5 apart. In the world the ray is fastest along z, but it crosses more samples
        // along x.
        ([0.6, 0.1, 1.0], 5.0, Axis::X, Axis::Z),
    ];
    for (direction, slice, main, other) in cases {
        let largest = |axis: Axis| {
            let data = Data::new([11; 3], layers(axis)).with_spacing([1.0, 1.0, slice]);
            let mut camera = front([5.0, 5.125, 5.25 * slice], 1.0);
            camera.orientation = DQuat::from_rotation_arc(DVec3::Z, unit(direction));
            pixel(&data, &view(&data.info, PLAIN), camera)[0]
        };
        assert_eq!(largest(main), 200, "{direction:?}");
        assert!(largest(other) < 195, "{direction:?}: {}", largest(other));
    }
}

/// The eye is 0.6 before slice 0, and the outer rays go 2 samples to the side for each slice. On
/// layers of x they find 200. On those of z they would be at 11.2, 12.2 and so on, and find 180.
#[test]
fn every_ray_of_a_perspective_view_has_its_own_main_axis() {
    let data = Data::new([21, 1, 8], layers(Axis::X));
    let camera = Camera::Volume(eye([10.0, 0.0, -0.6]));
    let picture = data.draw(&view(&data.info, PLAIN), camera, [3, 1], 0);
    assert_eq!(row(&picture, 0), [Some(200), Some(100), Some(200)]);
}

/// Two bright samples at opposite corners of a square. The ray passes between them.
#[test]
fn there_is_a_plane_between_two_layers_but_not_for_the_mean() {
    let data = Data::new([2, 1, 2], |at| if at.x == at.z { 0.0 } else { 200.0 });
    let plain = view(&data.info, PLAIN);
    let camera = turned(front([0.5, 0.0, 0.5], 1.0), PI / 4.0);
    assert_eq!(pixel(&data, &plain, camera), [100; 3], "the average of all four");
    let mean = VolumeStyle { mode: VolumeMode::Mean, ..plain.volume };
    assert_eq!(pixel(&data, &with(&plain, mean), camera), [0; 3]);
}

#[test]
fn a_ray_that_only_touches_the_data_is_background() {
    let data = Data::new([4, 1, 4], |_| 200.0);
    let plain = view(&data.info, PLAIN);
    for mode in MODES {
        let view = with(&plain, VolumeStyle { mode, lighting: 0.0, ..solid() });
        // The eye is 0.01 and 0.001 before the end of the data.
        assert_eq!(pixel(&data, &view, eye([2.0, 0.0, 3.49])), [200; 3], "{mode:?}");
        assert_eq!(pixel(&data, &view, eye([2.0, 0.0, 3.499])), BACKGROUND.0, "{mode:?}");
        // A ray at 45 degrees that cuts off 0.01 of a corner, and one that passes it.
        let corner = |inside: f64| turned(front([3.5 - inside, 0.0, -0.5], 1.0), PI / 4.0);
        assert_eq!(pixel(&data, &view, corner(0.01)), [200; 3], "{mode:?}");
        assert_eq!(pixel(&data, &view, corner(-0.0005)), BACKGROUND.0, "{mode:?}");
        // The same at a corner of a cut, which would show the slice.
        let mut cut = view.clone();
        cut.volume.clip[2] = [0.5, 1.0];
        let corner = |inside: f64| turned(front([3.5 - inside, 0.0, 1.5], 1.0), PI / 4.0);
        assert_eq!(pixel(&data, &cut, corner(0.01)), [200; 3], "{mode:?}");
        assert_eq!(pixel(&data, &cut, corner(-0.0005)), BACKGROUND.0, "{mode:?}");
    }
}

// Step 4: the value.

/// A ray at (¼, ¼) through eight samples. Three quarters times three quarters of the first
/// one of a layer, and so on.
#[test]
fn values_between_samples_are_trilinear() {
    let codes = [[[16.0, 32.0], [48.0, 240.0]], [[80.0, 96.0], [112.0, 176.0]]];
    let data = Data::new([2; 3], |at| codes[at.z as usize][at.y as usize][at.x as usize]);
    let plain = view(&data.info, PLAIN);
    let camera = front([0.25, 0.25, 0.0], 1.0);
    // Layers: 9 + 6 + 9 + 15 = 39 and 45 + 18 + 21 + 11 = 95.
    assert_eq!(pixel(&data, &plain, camera), [95; 3]);
    let mean = VolumeStyle { mode: VolumeMode::Mean, ..plain.volume };
    assert_eq!(pixel(&data, &with(&plain, mean), camera), [67; 3]);
    assert_eq!(pixel(&data, &nearest(&plain), camera), [80; 3]);
}

#[test]
fn a_value_needs_samples_with_half_of_its_weight() {
    let data = Data::new([2, 1, 1], |at| if at.x == 0 { 100.0 } else { f64::NAN });
    // Positions 0, ¼, ½, ¾ and 1.
    let camera = Camera::Volume(front([0.5, 0.0, 0.0], 0.25));
    let picture = data.draw(&view(&data.info, PLAIN), camera, [5, 1], 0);
    assert_eq!(row(&picture, 0), [Some(100), Some(100), Some(100), None, None]);
}

#[test]
fn data_without_values_is_background_in_every_mode() {
    let mut data = Data::new([4; 3], |_| 7.0);
    data.info.no_data = Some(7.0);
    let plain = view(&data.info, PLAIN);
    for mode in MODES {
        let clip = [[0.0, 1.0], [0.0, 1.0], [0.5, 1.0]];
        let view = with(&plain, VolumeStyle { mode, clip, surface: 0.0, ..solid() });
        assert_eq!(pixel(&data, &view, front([1.5; 3], 1.0)), BACKGROUND.0, "{mode:?}");
    }
}

// Step 5: modes.

/// Along every axis, one ray per sample. The slab of the slice view shows the same.
/// Contract C55: projections are not lit.
#[test]
fn straight_projections_are_exact() {
    let data = Data::new([9, 7, 8], noise);
    let plain = view(&data.info, PLAIN);
    for (viewpoint, size, depth) in
        [(Viewpoint::Front, [9, 7], 8), (Viewpoint::Top, [9, 8], 7), (Viewpoint::Side, [8, 7], 9)]
    {
        let orientation = VolumeCamera::orientation_for(SpaceFrame::Image, viewpoint);
        let camera = VolumeCamera { orientation, ..front([4.0, 3.0, 3.5], 1.0) };
        let draw = |mode| {
            let style = VolumeStyle { mode, lighting: 1.0, ..plain.volume };
            data.draw(&with(&plain, style), Camera::Volume(camera), size, 0)
        };
        let (maximum, mean) = (draw(VolumeMode::Maximum), draw(VolumeMode::Mean));
        for (x, y) in (0..size[1]).flat_map(|y| (0..size[0]).map(move |x| (x, y))) {
            let codes = (0..depth).map(|i| {
                let [x, y, z] = match viewpoint {
                    Viewpoint::Top => [x, i, 7 - y],
                    Viewpoint::Side => [i, y, 7 - x],
                    _ => [x, y, i],
                };
                noise(At { level: 0, time: 0, channel: 0, x, y, z })
            });
            let largest = codes.clone().fold(0.0, f64::max);
            assert_eq!(grey(&maximum, x, y).map(f64::from), Some(largest), "{viewpoint:?}");
            let average = codes.sum::<f64>() / f64::from(depth);
            let shown = f64::from(grey(&mean, x, y).unwrap());
            assert!((shown - average).abs() < 0.501, "{viewpoint:?}: {shown}, not {average}");
        }
    }

    let camera = PlaneCamera { normal: Axis::Z, center: DVec3::new(4.0, 3.0, 0.0), scale: 1.0 };
    let slab = |projection| {
        let view = View { slab: Slab::of(99, projection), ..plain.clone() };
        data.draw(&view, Camera::Plane(camera), [9, 7], 0)
    };
    let volume = |mode| {
        let view = with(&plain, VolumeStyle { mode, ..plain.volume });
        data.draw(&view, Camera::Volume(front([4.0, 3.0, 3.5], 1.0)), [9, 7], 0)
    };
    assert_eq!(volume(VolumeMode::Maximum), slab(Projection::Maximum));
    assert_matches("mean", &slab(Projection::Mean), &volume(VolumeMode::Mean), Tolerance::SLICE);
}

/// With a negative slope the largest physical value is the smallest code. The direction of
/// the window plays no part.
#[test]
fn the_maximum_is_the_largest_physical_value() {
    let codes = [150.0, 50.0, 100.0];
    let mut data = Data::new([1, 1, 3], |at| codes[at.z as usize]);
    data.info.channels[0].scale = ValueScale::new(-1.0, 255.0).unwrap();
    let mut view = view(&data.info, PLAIN);
    assert_eq!(pixel(&data, &view, front([0.0; 3], 1.0)), [205; 3]);
    let backwards = Window { low: 255.0, high: 0.0 };
    for (window, invert) in [(PLAIN, true), (backwards, false)] {
        (view.channels[0].window, view.channels[0].invert) = (Some(window), invert);
        assert_eq!(pixel(&data, &view, front([0.0; 3], 1.0)), [50; 3]);
    }
}

/// Contract C55: the largest average of [0, 0, 0, 255] is 64, and the level says so.
#[test]
fn a_coarse_level_has_a_smaller_maximum() {
    let data = Data::new([2, 2, 1], |at| match (at.level, at.x, at.y) {
        (0, 1, 1) => 255.0,
        (0, ..) => 0.0,
        _ => 63.75,
    });
    let data = data.with_averages([2, 2, 1]);
    let view = view(&data.info, PLAIN);
    let camera = Camera::Volume(front([0.5, 0.5, 0.0], 2.0));
    assert_eq!(
        [0, 1].map(|l| grey(&data.draw(&view, camera, [1, 1], l), 0, 0)),
        [Some(255), Some(64)]
    );
}

#[test]
fn every_channel_has_its_own_maximum_and_mean() {
    let codes = [[200.0, 0.0, 10.0], [f64::NAN, 30.0, 90.0]];
    let data =
        Data::new([1, 1, 3], |at| codes[at.channel as usize][at.z as usize]).with_channels(2);
    let plain = view(&data.info, PLAIN);
    assert_eq!(pixel(&data, &plain, front([0.0; 3], 1.0)), [200, 90, 0]);
    let mean = VolumeStyle { mode: VolumeMode::Mean, ..plain.volume };
    assert_eq!(pixel(&data, &with(&plain, mean), front([0.0; 3], 1.0)), [70, 60, 0]);
}

/// Three channels that are red, green and blue.
fn in_colour<F: Fn(At) -> f64>(size: [u32; 3], code: F) -> Data<F> {
    let mut data = Data::new(size, code).with_channels(3);
    data.info.semantics = Semantics::Rgb;
    data.info.voxel = VoxelType::U8;
    data
}

/// One slice in four is red, and the others are cyan. No sample is white, as the maximum would
/// say.
#[test]
fn colour_volumes_are_averages_unless_they_are_matter() {
    let data =
        in_colour([1, 1, 4], |at| if (at.z == 2) == (at.channel == 0) { 255.0 } else { 0.0 });
    let plain = view(&data.info, PLAIN);
    for mode in [VolumeMode::Mean, VolumeMode::Maximum, VolumeMode::Surface] {
        let view = with(&plain, VolumeStyle { mode, ..solid() });
        assert_eq!(pixel(&data, &view, front([0.0; 3], 1.0)), [64, 191, 191], "{mode:?}");
    }
}

/// The brightest of its three colours makes a sample opaque, and it is seen in all three.
#[test]
fn matter_in_colour_has_the_colour_of_the_sample() {
    let codes = [[204.0, 102.0, 51.0], [0.0, 51.0, 255.0]];
    let data = in_colour([1, 1, 2], |at| codes[at.z as usize][at.channel as usize]);
    let plain = view(&data.info, PLAIN);
    let camera = front([0.0; 3], 1.0);
    // Only the nearest sample is seen, from the front and from behind.
    let opaque = with(&plain, solid());
    assert_eq!(pixel(&data, &opaque, camera), [204, 102, 51]);
    assert_eq!(pixel(&data, &opaque, turned(camera, PI)), [0, 51, 255]);
    // With a window of half the range all of it is twice as bright, and 408 is 255.
    let brighter = with(&view(&data.info, Window::new(0.0, 127.5)), solid());
    assert_eq!(pixel(&data, &brighter, camera), [255, 204, 102]);
    // The first counts for ¾ of a sample with 0.8 of the density, the second for 1¼:
    // 0.4512 · first + 0.5488 · 0.7135 · second + 0.1572 · background.
    let thin = nearest(&with(&plain, VolumeStyle { density: 1.0, ..solid() }));
    assert_eq!(pixel(&data, &thin, camera), [93, 69, 128]);
}

/// Two samples of brightness 0.6 and 1. The floor of 0.2 makes their extinctions 0.5 and 1.
#[test]
fn a_composite_can_be_worked_out_on_paper() {
    let data = Data::new([1, 1, 2], |at| [153.0, 255.0][at.z as usize]);
    let plain = view(&data.info, PLAIN);
    let style = VolumeStyle { density: 1.0, floor: 0.2, lighting: 1.0, ..solid() };
    let linear = with(&plain, style);
    let camera = front([0.0; 3], 1.0);
    // The first counts for ¾ of a sample, the average of both for ½, the second for ¾:
    // 0.3127 · 0.6 + 0.6873 · 0.3127 · 0.8 + 0.4724 · 0.5276 + 0.2231 · background.
    assert_eq!(pixel(&data, &linear, camera), [157, 159, 163]);
    // The middle between the two belongs to the second one, so ¾ and 1¼:
    // 0.3127 · 0.6 + 0.6873 · 0.7135 + 0.1969 · background.
    assert_eq!(pixel(&data, &nearest(&linear), camera), [175, 176, 179]);
    // From behind: 0.7135 + 0.2865 · 0.3127 · 0.6 + 0.1969 · background.
    assert_eq!(pixel(&data, &nearest(&linear), turned(camera, PI)), [197, 199, 202]);
}

#[test]
fn missing_samples_are_transparent() {
    let data = Data::new([1, 1, 3], |at| if at.z == 1 { f64::NAN } else { 255.0 });
    let style = VolumeStyle { density: 1.0, ..solid() };
    let view = nearest(&with(&view(&data.info, PLAIN), style));
    // The first counts for ¾ of a sample and the last for 1¼, together 2.
    assert_eq!(pixel(&data, &view, front([0.0; 3], 1.0)), [222, 223, 225]);
}

/// A dark sample in front of a white one. It hides 0.9964 of it, and then 0.9924.
#[test]
fn a_ray_ends_when_little_is_left_to_see() {
    let data = Data::new([1, 1, 2], |at| [2.0, 255.0][at.z as usize]);
    let plain = nearest(&view(&data.info, PLAIN));
    let dense = |density| with(&plain, VolumeStyle { density, ..solid() });
    let camera = front([0.0; 3], 1.0);
    // Extinctions of 7.5 and 6.5 over ¾ of a sample. White would add 0.92 and 1.95.
    assert_eq!(pixel(&data, &dense(7.5 * 127.5), camera), [2; 3]);
    assert_eq!(pixel(&data, &dense(6.5 * 127.5), camera), [4; 3]);
}

/// Red at 0.5 and green at 1 are one matter: the brighter one makes it opaque, both colour
/// it.
#[test]
fn the_brightest_channel_sets_the_opacity() {
    let shown = |codes: [f64; 2], window, style| {
        let data = Data::new([1, 1, 1], |at| codes[at.channel as usize]).with_channels(2);
        pixel(&data, &with(&view(&data.info, window), style), front([0.0; 3], 1.0))
    };
    // 1 - 1/e = 0.6321, and 0.3679 of the background.
    let thin = VolumeStyle { density: 1.0, ..solid() };
    assert_eq!(shown([127.5, 255.0], PLAIN, thin), [84, 167, 12]);
    // The green one is brighter by 0.001. That is too little to be lit in place of the red one, but
    // only the green one is above the floor.
    let bright = VolumeStyle { floor: 0.999, ..solid() };
    assert_eq!(shown([999.0, 1000.0], Window::new(0.0, 1000.0), bright), [255, 255, 0]);
}

/// Three white channels that rise across the view by 0, 50 and 2 per sample. The light on them is
/// 1, 1 - 0.7 · 0.998 and 1 - 0.7 / 2, so the grey level tells which of them is lit. A later one has
/// to be clearly brighter than an earlier one.
#[test]
fn rounding_does_not_choose_the_channel_that_is_lit() {
    let shown = |codes: [f64; 3]| {
        let data = Data::new([3, 1, 1], |at| {
            let channel = at.channel as usize;
            codes[channel] + [0.0, 50.0, 2.0][channel] * (f64::from(at.x) - 1.0)
        })
        .with_channels(3);
        let mut view = view(&data.info, Window::new(0.0, 200.0));
        view.volume = VolumeStyle { lighting: 1.0, ..solid() };
        for channel in &mut view.channels {
            channel.color = ChannelColor::Solid(Rgb([255; 3]));
        }
        pixel(&data, &view, front([1.0, 0.0, 0.0], 1.0))
    };
    let [first, second, third] = [[255; 3], [77; 3], [166; 3]];
    assert_eq!(shown([100.0, 100.0, 0.0]), first);
    assert_eq!(shown([100.0, 100.3, 0.0]), first, "0.0015 of the window");
    assert_eq!(shown([100.0, 100.6, 0.0]), second, "0.003 of the window");
    // The third is only 0.0015 above the second, but that one did not take the place of the first.
    assert_eq!(shown([100.0, 100.3, 100.6]), third);
    assert_eq!(shown([100.0, 100.6, 100.9]), second);
}

/// 200 planes or more of 0.2 % each. The gradient runs across the view, so the light is
/// 1 - 0.7 · 100/101 on all of them.
#[test]
fn matter_is_lit_however_thin_it_is() {
    let data = Data::new([9, 1, 200], |at| f64::from(at.x));
    let view = view(&data.info, Window::new(0.0, 10.0));
    let view = with(&view, VolumeStyle { density: 0.01, lighting: 1.0, ..solid() });
    // 1 - exp(-0.01 · 0.4 · 200) = 0.5507 of 102 · 0.3069. Without light it would be [60, 64, 71].
    assert_eq!(pixel(&data, &view, front([4.0, 0.0, 0.0], 1.0)), [21, 25, 32]);
}

/// The code is the position along x, which averages of blocks do not change. So no level makes the
/// matter thinner, denser, darker or brighter.
#[test]
fn matter_does_not_change_with_the_level() {
    let data = Data::new([40, 4, 40], |at| {
        let block = f64::from(1 << at.level);
        block * f64::from(at.x) + (block - 1.0) / 2.0
    });
    let data = data.with_averages([2; 3]).with_averages([4; 3]);
    let view = view(&data.info, Window::new(0.0, 100.0));
    let view = with(&view, VolumeStyle { density: 0.1, lighting: 1.0, ..solid() });
    let camera = Camera::Volume(front([19.5, 1.5, 19.5], 1.0));
    // Of 0.195 · 255 there is 1 - exp(-0.1 · 0.195 · 40) = 0.5416. It rises by 0.01 per finest
    // sample, so the light is 1 - 0.7 / 2.
    for level in 0..3 {
        assert_eq!(color(&data.draw(&view, camera, [1, 1], level), 0, 0), [22, 25, 33], "{level}");
    }
}

/// Two white channels at 0.8 are white, not 1.6 times as bright.
#[test]
fn a_mixed_colour_is_limited_before_it_is_blended() {
    let data = Data::new([1, 1, 1], |_| 204.0).with_channels(2);
    let mut view = view(&data.info, PLAIN);
    view.volume = VolumeStyle { density: 1.0, ..solid() };
    for channel in &mut view.channels {
        channel.color = ChannelColor::Solid(Rgb([255; 3]));
    }
    // 1 - exp(-0.8) = 0.5507 of white, and 0.4493 of the background.
    assert_eq!(pixel(&data, &view, front([0.0; 3], 1.0)), [144, 148, 155]);
}

/// The code rises along the ray. Where it reaches the threshold, the surface has the full
/// colour of the channel, not the colour of the slice.
#[test]
fn a_surface_has_the_colour_of_its_channel() {
    let data = Data::new([1, 1, 5], |at| f64::from(at.z) * 40.0);
    let plain = view(&data.info, PLAIN);
    let surface = |surface| {
        let style = VolumeStyle { mode: VolumeMode::Surface, surface, ..plain.volume };
        pixel(&data, &with(&plain, style), front([0.0; 3], 1.0))
    };
    assert_eq!(surface(0.3), [255; 3]);
    assert_eq!(surface(0.7), BACKGROUND.0, "the largest is 160 of 255");
}

/// Matter can be exactly as bright as the threshold.
#[test]
fn a_surface_is_reached_a_hair_below_the_threshold() {
    let shown = |code: f64| {
        let data = Data::new([1, 1, 5], |at| if at.z < 2 { 0.0 } else { code });
        let style = VolumeStyle { mode: VolumeMode::Surface, surface: 0.3, ..solid() };
        let view = with(&view(&data.info, Window::new(0.0, 1100.0)), style);
        pixel(&data, &view, front([0.0; 3], 1.0))
    };
    assert_eq!(shown(330.0), [255; 3]);
    assert_eq!(shown(328.0), [255; 3], "0.0018 of the window below");
    assert_eq!(shown(327.0), BACKGROUND.0);
}

/// The threshold is a brightness: what is left after gamma and inversion.
#[test]
fn a_surface_is_where_the_picture_gets_bright() {
    let shown = |before, behind, gamma, invert| {
        let data = Data::new([1, 1, 5], |at| if at.z < 2 { before } else { behind });
        let mut view = view(&data.info, PLAIN);
        (view.channels[0].gamma, view.channels[0].invert) = (gamma, invert);
        let style = VolumeStyle { mode: VolumeMode::Surface, surface: 0.5, ..solid() };
        pixel(&data, &with(&view, style), front([0.0; 3], 1.0))
    };
    assert_eq!(shown(0.0, 100.0, 1.0, false), BACKGROUND.0, "0.39");
    assert_eq!(shown(0.0, 100.0, 2.0, false), [255; 3], "√0.39 = 0.63");
    // Inverted, the ray does not start inside, where the slice would be black.
    assert_eq!(shown(255.0, 0.0, 1.0, true), [255; 3]);
}

/// Codes jump from 0 to 200 between slices 1 and 2. Half the window is reached after 9/32 of the
/// way from plane 1½ to plane 2. The second channel is brighter by one code there, but both cross
/// in the same step. It also rises by 40 per sample across the view.
#[test]
fn a_surface_has_the_light_of_its_own_channel() {
    let data = Data::new([9, 1, 5], |at| {
        let beside = if at.channel == 0 { 0.0 } else { 1.0 + 40.0 * (f64::from(at.x) - 4.0) };
        beside + if at.z < 2 { 0.0 } else { 200.0 }
    })
    .with_channels(2);
    let mut view = view(&data.info, PLAIN);
    view.volume = VolumeStyle { mode: VolumeMode::Surface, surface: 0.5, lighting: 1.0, ..solid() };
    let camera = front([4.0, 0.0, 0.0], 1.0);
    assert_eq!(pixel(&data, &view, camera), [255, 0, 0]);
    view.channels.reverse();
    // The gradient is (40, 0, 100): 1 - 0.7 · 0.9994 · (1 - 100 / 107.7) = 0.95.
    assert_eq!(pixel(&data, &view, camera), [0, 242, 0]);
}

/// The gradient runs across the view, so any light would be dim.
#[test]
fn a_ray_that_starts_inside_an_object_shows_the_slice() {
    let data = Data::new([9, 1, 4], |at| f64::from(at.x * 20 + at.z));
    let mut view = view(&data.info, PLAIN);
    view.volume = VolumeStyle {
        mode: VolumeMode::Surface,
        surface: 0.5,
        lighting: 1.0,
        ..VolumeStyle::default()
    };
    let at_x = |x| front([x, 0.0, 0.0], 1.0);
    assert_eq!(pixel(&data, &view, at_x(7.0)), [140; 3], "at the edge of the data");
    view.volume.clip[2] = [0.5, 1.0];
    assert_eq!(pixel(&data, &view, at_x(7.0)), [142; 3], "at a cut");
    assert_eq!(pixel(&data, &view, at_x(5.0)), BACKGROUND.0, "never above 103");
}

/// Along the ray the code is `50 + 10, 40, 90` at slices 1, 2 and 3, and the slope across it
/// is 10. The surface is at code 67, which is `z = 1.2333`. Bisection finds 1.2344 = 1 +
/// 15/64. There the slope along the ray is 20 · 1.2344.
#[test]
fn a_surface_is_refined_between_planes() {
    let along = [0.0, 10.0, 40.0, 90.0, 160.0];
    let data = Data::new([11, 1, 5], |at| f64::from(at.x) * 10.0 + along[at.z as usize]);
    let mut view = view(&data.info, Window::new(0.0, 134.0));
    view.volume.mode = VolumeMode::Surface;
    view.volume.lighting = 1.0;
    // 1 - 0.7 · 0.9975 · (1 - 24.6875 / 26.6359) = 0.9489. At plane 1½ it would be 246.
    assert_eq!(pixel(&data, &view, front([5.0, 0.0, 0.0], 1.0)), [242; 3]);
}

/// A sheet in slice 2, which the nearest sample shows from `z = 1½` on. Before that, the
/// gradient runs along the view, and in the sheet it runs across it.
#[test]
fn a_surface_is_lit_where_it_reaches_the_threshold() {
    let data = Data::new([9, 1, 5], |at| if at.z == 2 { f64::from(100 + 10 * at.x) } else { 0.0 });
    let mut view = nearest(&view(&data.info, Window::new(0.0, 200.0)));
    view.volume.mode = VolumeMode::Surface;
    view.volume.lighting = 1.0;
    // m = 0.05, w = 25/26 and 1 - 0.7 w = 0.3269.
    assert_eq!(pixel(&data, &view, front([4.0, 0.0, 0.0], 1.0)), [83; 3]);
}

/// Codes rise from 0 to 100 between slices 1 and 2. With the threshold at half the window,
/// a channel whose window ends at `2 c` crosses at code `c`, after `c / 50` of the way
/// between two planes.
#[test]
fn the_nearest_crossing_wins() {
    let data = Data::new([1, 1, 4], |at| if at.z < 2 { 0.0 } else { 100.0 }).with_channels(2);
    let mut view = view(&data.info, PLAIN);
    view.volume.mode = VolumeMode::Surface;
    let mut first = |crossings: [f64; 2]| {
        for (channel, crossing) in view.channels.iter_mut().zip(crossings) {
            channel.window = Some(Window::new(0.0, crossing * 100.0));
        }
        pixel(&data, &view, front([0.0; 3], 1.0))
    };
    let (red, green) = ([255, 0, 0], [0, 255, 0]);
    assert_eq!(first([0.8, 0.4]), green);
    assert_eq!(first([0.4, 0.8]), red);
    // In steps of 1/32: 16 and 15.
    assert_eq!(first([0.48, 0.46]), green);
    // Both 15, so the first in the list.
    assert_eq!(first([0.465, 0.44]), red);
    // In different steps between planes: 1.7 is behind 1.3.
    assert_eq!(first([1.4, 0.6]), green);
}

// Step 6: cut faces.

/// Contract C55: the face of a cut shows the slice, unlit, with the colours of the slice
/// view. Contract C26: the same grey in 2D and 3D.
#[test]
fn a_cut_shows_the_slice_it_exposes() {
    let data = Data::new([12, 9, 10], noise).with_channels(2);
    let mut plain = view(&data.info, Window::new(20.0, 180.0));
    plain.channels[1].gamma = 1.8;
    plain.focus.z = 3.0;
    let slice = PlaneCamera { normal: Axis::Z, center: DVec3::new(5.5, 4.0, 0.0), scale: 1.0 };
    let volume = Camera::Volume(front([5.5, 4.0, 4.5], 1.0));
    for mixing in [Mixing::Add, Mixing::Maximum] {
        plain.mixing = mixing;
        let expected = data.draw(&plain, Camera::Plane(slice), [12, 9], 0);
        // Not even a density of 0 makes a face transparent. 0.32 · 10 rounds to 3.
        let clip = [[0.0, 1.0], [0.0, 1.0], [0.32, 1.0]];
        let style = VolumeStyle { clip, density: 0.0, lighting: 1.0, ..solid() };
        assert_eq!(data.draw(&with(&plain, style), volume, [12, 9], 0), expected);
        // Without faces there is nothing.
        let style = VolumeStyle { cut_faces: false, ..style };
        let empty = data.draw(&with(&plain, style), volume, [12, 9], 0);
        assert!(empty.pixels().iter().all(|p| p[..3] == BACKGROUND.0));
    }
}

/// Slices are uniform: 10, 20, 30 and so on.
#[test]
fn a_face_is_where_a_ray_enters_through_a_cut() {
    let data = Data::new([12, 3, 8], |at| f64::from(at.z + 1) * 10.0);
    let plain = view(&data.info, PLAIN);
    let empty = VolumeStyle { density: 0.0, lighting: 1.0, ..solid() };
    let shown = |clip, camera| {
        let clip = [[0.0, 1.0], [0.0, 1.0], clip];
        pixel(&data, &with(&plain, VolumeStyle { clip, ..empty }), camera)
    };
    let camera = front([5.5, 1.0, 3.5], 1.0);
    for angle in [0.0, 0.4, -0.7] {
        assert_eq!(shown([0.25, 1.0], turned(camera, angle)), [30; 3], "{angle}");
        assert_eq!(shown([0.0, 0.75], turned(camera, PI + angle)), [60; 3], "{angle}");
        // The ray leaves through the cut, or there is none.
        assert_eq!(shown([0.0, 0.75], turned(camera, angle)), BACKGROUND.0, "{angle}");
        assert_eq!(shown([0.0, 1.0], turned(camera, angle)), BACKGROUND.0, "{angle}");
        // These round to all 8 slices, so nothing is cut away.
        for turn in [0.0, PI] {
            let camera = turned(camera, turn + angle);
            assert_eq!(shown([0.01, 0.99], camera), BACKGROUND.0, "{angle} + {turn}");
        }
    }
    // An eye inside does not enter.
    assert_eq!(shown([0.25, 1.0], eye([5.5, 1.0, 5.0])), BACKGROUND.0);
    // Projections have no faces.
    let clip = [[0.0, 1.0], [0.0, 1.0], [0.25, 1.0]];
    let style = VolumeStyle { mode: VolumeMode::Maximum, clip, ..empty };
    assert_eq!(pixel(&data, &with(&plain, style), camera), [80; 3]);
}

/// The ray goes through an edge of the box: two of its sides are at 1½, and for every sample along
/// the third axis it goes half a sample back on both. One of the sides is a cut. At the other one
/// the data ends.
#[test]
fn of_two_sides_at_once_a_ray_enters_through_that_of_the_first_axis() {
    for main in Axis::ALL {
        let [first, second] = main.others();
        for (cut, end, expected) in [(first, second, [100; 3]), (second, first, BACKGROUND.0)] {
            let mut size = [4; 3];
            size[end.index()] = 2;
            let mut columns = [DVec3::new(0.5, 0.5, 1.0); 3];
            (columns[first.index()], columns[second.index()]) = (DVec3::X, DVec3::Y);
            let [x, y, z] = columns;
            let mut data = Data::new(size, |_| 100.0);
            data.info.space.index_to_world = DAffine3::from_cols(x, y, z, DVec3::ZERO);
            let mut view = view(&data.info, PLAIN);
            // Without density nothing but a face is seen.
            view.volume = VolumeStyle { density: 0.0, ..solid() };
            view.volume.clip[cut.index()] = [0.0, 0.5];
            // It meets the edge at the centre of slice 1 of the third axis.
            let shown = pixel(&data, &view, front([2.0, 2.0, 1.0], 1.0));
            assert_eq!(shown, expected, "{main:?}: a cut across {cut:?}");
        }
    }
}

/// The code depends on x. The ray meets the cut at `z = 1½` and `x = 4.3`, and the centre of
/// slice 2 at `x = 4.7`.
#[test]
fn a_face_shows_the_place_where_the_ray_enters() {
    let data = Data::new([12, 1, 6], |at| f64::from(at.x) * 10.0);
    let mut view = view(&data.info, PLAIN);
    // Without density nothing but the face is seen.
    view.volume = VolumeStyle { density: 0.0, ..solid() };
    view.volume.clip[2] = [1.0 / 3.0, 1.0];
    let camera = turned(front([4.3, 0.0, 1.5], 1.0), 0.7);
    assert_eq!(pixel(&data, &view, camera), [43; 3]);
    assert_eq!(pixel(&data, &nearest(&view), camera), [40; 3]);
}

/// The eye is 4½ slices before the cut, so the outer rays meet it 9 samples beside the middle one.
#[test]
fn a_face_is_seen_in_perspective_too() {
    let data = Data::new([25, 1, 8], |at| f64::from(at.x) * 10.0);
    let mut view = view(&data.info, PLAIN);
    view.volume = VolumeStyle { density: 0.0, ..solid() };
    view.volume.clip[2] = [0.25, 1.0];
    let picture = data.draw(&view, Camera::Volume(eye([12.0, 0.0, -3.0])), [3, 1], 0);
    assert_eq!(row(&picture, 0), [Some(30), Some(120), Some(210)]);
}

/// Coarse samples of 2 and of 4 slices.
#[test]
fn a_face_on_a_coarse_level_shows_the_sample_that_covers_the_slice() {
    let data = Data::new([1, 1, 8], |at| f64::from(at.z + 1) * 50.0)
        .with_averages([1, 1, 2])
        .with_averages([1, 1, 4]);
    let mut view = view(&data.info, PLAIN);
    view.volume = solid();
    let mut shown = |first_slice: f64, level| {
        view.volume.clip[2] = [first_slice / 8.0, 1.0];
        let camera = Camera::Volume(front([0.0; 3], 1.0));
        grey(&data.draw(&view, camera, [1, 1], level), 0, 0).unwrap()
    };
    assert_eq!([1.0, 2.0, 3.0, 4.0, 5.0].map(|slice| shown(slice, 1)), [50, 100, 100, 150, 150]);
    assert_eq!([1.0, 3.0, 4.0, 7.0].map(|slice| shown(slice, 2)), [50, 50, 100, 100]);
}

/// Five samples for eight slices. The second one covers slices 1.1 to 2.7, so slice 1 ends in it
/// and slice 3 begins in it, but the centres of both are elsewhere.
#[test]
fn a_face_shows_the_sample_at_the_centre_of_the_slice() {
    let data = Data::new([1, 1, 8], |at| f64::from(at.z + 1) * 50.0).with_level(
        [1, 1, 5],
        [1.0, 1.0, 1.6],
        [0.0, 0.0, 0.3],
    );
    let mut view = view(&data.info, PLAIN);
    let mut shown = |clip, camera| {
        view.volume = VolumeStyle { density: 0.0, ..solid() };
        view.volume.clip[2] = clip;
        grey(&data.draw(&view, Camera::Volume(camera), [1, 1], 1), 0, 0)
    };
    let camera = front([0.0; 3], 1.0);
    let first = [1.0, 2.0, 3.0, 4.0, 5.0].map(|slice| shown([slice / 8.0, 1.0], camera));
    assert_eq!(first, [50, 100, 150, 150, 200].map(Some));
    // From behind: the last slice that stays.
    let last = [1.0, 2.0, 3.0, 4.0, 5.0]
        .map(|slice| shown([0.0, (slice + 1.0) / 8.0], turned(camera, PI)));
    assert_eq!(last, [50, 100, 150, 150, 200].map(Some));
}

/// The level has slices 0, 4, 8 and 12, or a hair beside them. A cut before slice 2 runs through
/// the first of them, but slice 2 belongs to the second one: it is on the edge between the two.
#[test]
fn a_face_on_every_fourth_slice_shows_the_nearest_one() {
    for error in [-1e-9, 0.0, 1e-9] {
        let data = Data::new([1, 1, 16], |at| f64::from(at.z + 1) * 50.0).with_level(
            [1, 1, 4],
            [1.0, 1.0, 4.0],
            [0.0, 0.0, error],
        );
        let mut view = view(&data.info, PLAIN);
        let mut shown = |clip, camera| {
            view.volume = VolumeStyle { density: 0.0, ..solid() };
            view.volume.clip[2] = clip;
            grey(&data.draw(&view, Camera::Volume(camera), [1, 1], 1), 0, 0)
        };
        let camera = front([0.0; 3], 1.0);
        let first = [1.0, 2.0, 3.0, 5.0, 6.0].map(|slice| shown([slice / 16.0, 1.0], camera));
        assert_eq!(first, [50, 100, 100, 100, 150].map(Some), "{error}");
        // From behind: the last slice that stays.
        let last = [1.0, 2.0, 5.0, 6.0, 9.0]
            .map(|slice| shown([0.0, (slice + 1.0) / 16.0], turned(camera, PI)));
        assert_eq!(last, [50, 100, 100, 150, 150].map(Some), "{error}");
    }
}

#[test]
fn a_ray_goes_on_through_a_hole_in_a_face() {
    let data = Data::new([3, 1, 4], |at| match (at.x, at.z) {
        (1, 2) => f64::NAN,
        (x, z) => f64::from(x + 3 * z) * 10.0,
    });
    let mut view = nearest(&view(&data.info, PLAIN));
    view = with(&view, solid());
    view.volume.clip[2] = [0.5, 1.0];
    let camera = Camera::Volume(front([1.0, 0.0, 0.0], 1.0));
    let picture = data.draw(&view, camera, [3, 1], 0);
    // In the middle column slice 3 is behind the hole.
    assert_eq!(row(&picture, 0), [Some(60), Some(100), Some(80)]);
}

// Step 7: light.

/// The gradient runs across the view, so the light has all of its effect, `1 - 0.7 w`.
#[test]
fn flat_data_is_not_lit() {
    let data = Data::new([101, 1, 1], |at| f64::from(at.x));
    let shown = |window, x, lighting| {
        let style = VolumeStyle { lighting, ..solid() };
        pixel(&data, &with(&view(&data.info, window), style), front([x, 0.0, 0.0], 1.0))[0]
    };
    // The brightness is 0.4, which is 102. It changes by 0.1 per sample: w = 100/101.
    assert_eq!(shown(Window::new(0.0, 10.0), 4.0, 0.0), 102);
    assert_eq!(shown(Window::new(0.0, 10.0), 4.0, 1.0), 31);
    // By 0.01 per sample: w = ½.
    assert_eq!(shown(Window::new(0.0, 100.0), 40.0, 1.0), 66);
    assert_eq!(shown(Window::new(0.0, 100.0), 40.0, 0.5), 84);
    // At the edge of the data the slope is halved, not infinite: w = 1/5, and n = 1.
    assert_eq!(shown(Window::new(0.0, 100.0), 100.0, 1.0), 219);
}

/// The view is turned by 30 degrees towards the gradient: `|g · v| = ½`, however thick the slice is.
#[test]
fn the_light_comes_from_the_viewer() {
    for thickness in [1.0, 3.0] {
        let data = Data::new([11, 1, 1], |at| f64::from(at.x)).with_spacing([1.0, 1.0, thickness]);
        let view = view(&data.info, Window::new(0.0, 10.0));
        let view = with(&view, VolumeStyle { lighting: 1.0, ..solid() });
        // The first plane is where the ray enters the slice, at x = 4.
        let camera = turned(front([4.0, 0.0, -0.5 * thickness], 1.0), FRAC_PI_6);
        // 102 · (1 - 0.7 · 100/101 · ½)
        assert_eq!(pixel(&data, &view, camera), [67; 3], "{thickness}");
    }
}

/// In the world the code rises by 10 per unit along x and along z. Slices are 3 units apart,
/// so by 30 per slice. The gradient is at 45 degrees to the view.
#[test]
fn gradients_are_those_of_the_world() {
    for unit in [1.0, 1e-3, 1e6] {
        let data = Data::new([9, 1, 6], |at| f64::from(at.x) * 10.0 + f64::from(at.z) * 30.0)
            .with_spacing([unit, unit, 3.0 * unit]);
        let view = view(&data.info, Window::new(0.0, 200.0));
        // At x = 4 the code is above the floor from slice 2 on: first at 2½, where it is 115.
        let view = with(&view, VolumeStyle { floor: 0.5, lighting: 1.0, ..solid() });
        let shown = pixel(&data, &view, front([4.0 * unit, 0.0, 0.0], unit));
        // m = 0.0707 and w = 50/51: 146.6 · (1 - 0.7 · 0.9804 · 0.2929).
        assert_eq!(shown, [117; 3], "{unit}");
    }
}

/// Each slice is shifted by half a sample to the right, and slices are 2 apart. The code is 10
/// times the number of the column, `10 (x - z / 4)`. So it rises along `(1, 0, -¼)`, although it
/// is the same in all slices.
#[test]
fn gradients_are_right_in_a_sheared_grid() {
    let mut data = Data::new([11, 1, 1], |at| f64::from(at.x) * 10.0);
    data.info.space.index_to_world =
        DAffine3::from_cols(DVec3::X, DVec3::Y, DVec3::new(0.5, 0.0, 2.0), DVec3::ZERO);
    let view = view(&data.info, Window::new(0.0, 100.0));
    let view = with(&view, VolumeStyle { lighting: 1.0, ..solid() });
    // The ray enters the slice half a slice below its centre, at column 4. There
    // m = 0.1031, w = 0.9907 and |g · v| = 0.2425, so the light on 102 is 0.4747.
    assert_eq!(pixel(&data, &view, front([3.75, 0.0, -1.0], 1.0)), [48; 3]);
}

/// The place is half way between two samples of the level. One of them to each side the code is 55
/// and 5, half as far 50 and 10.
#[test]
fn a_gradient_reaches_one_sample_of_the_level() {
    let data = Data::new([8, 1, 1], |at| [0.0, 10.0, 50.0, 60.0][at.x as usize]);
    let data = data.with_averages([2, 1, 1]);
    let view = view(&data.info, Window::new(-625.0, 625.0));
    let view = with(&view, VolumeStyle { lighting: 1.0, ..solid() });
    let picture = data.draw(&view, Camera::Volume(front([3.5, 0.0, 0.0], 1.0)), [1, 1], 1);
    // 12.5 codes per finest sample are 0.01 of the window: 133.6 · (1 - 0.7 / 2).
    assert_eq!(grey(&picture, 0, 0), Some(87));
}

/// White matter ends in the middle of the data, and where the data ends.
#[test]
fn a_missing_neighbour_is_dark() {
    for (code, invert) in [(255.0, false), (0.0, true)] {
        let data = Data::new([9, 1, 1], |at| if at.x < 5 { code } else { f64::NAN });
        let mut view = view(&data.info, PLAIN);
        view.channels[0].invert = invert;
        let view = with(&view, VolumeStyle { lighting: 1.0, ..solid() });
        let camera = Camera::Volume(front([4.0, 0.0, 0.0], 1.0));
        let greys = row(&data.draw(&view, camera, [9, 1], 0), 0);
        // m = ½ and w = 0.9996.
        let lit = [255, 255, 255, 255, 77].map(Some);
        assert_eq!(greys, [&lit[..], &[None; 4]].concat(), "inverted: {invert}");
    }
}

/// The brightness is ½ along the ray. Beside it slice 0 is flat, and slice 1 rises by 0.1 per
/// sample. The light is 1 on slice 0 and 1 - 0.7 · 100/101 on slice 1. The slice that the ray
/// meets first has 1¼ of the 2 samples, because the middle between the two has its light.
#[test]
fn between_two_layers_the_light_of_the_first_goes_on() {
    let data = Data::new([5, 1, 2], |at| 100.0 + f64::from(at.z) * (f64::from(at.x) - 2.0) * 20.0);
    let view = view(&data.info, Window::new(0.0, 200.0));
    let view = with(&view, VolumeStyle { density: 1.0, lighting: 1.0, ..solid() });
    let camera = front([2.0, 0.0, 0.5], 1.0);
    // 127.5 · (0.4647 + 0.1674 · 0.3069) + 0.3679 · background
    assert_eq!(pixel(&data, &view, camera), [69, 72, 78]);
    // 127.5 · (0.4647 · 0.3069 + 0.1674) + 0.3679 · background
    assert_eq!(pixel(&data, &view, turned(camera, PI)), [43, 46, 52]);
}

/// The ray goes through column 4, across slices of this thickness.
#[test]
fn a_plane_has_its_own_light_if_there_is_no_matter_before_it() {
    let above = |floor, code: &dyn Fn(At) -> f64, slices, thickness, density| {
        let data = Data::new([9, 1, slices], code).with_spacing([1.0, 1.0, thickness]);
        let view = view(&data.info, Window::new(0.0, 200.0));
        let view = with(&view, VolumeStyle { density, floor, lighting: 1.0, ..solid() });
        pixel(&data, &view, front([4.0, 0.0, 0.0], 1.0))
    };
    let shown = |code: &dyn Fn(At) -> f64, slices, thickness, density| {
        above(0.0, code, slices, thickness, density)
    };
    let beside = |at: At| f64::from(at.x) - 4.0;
    // The first plane is half a slice before the first layer. The code there is 40. It rises by
    // 10 per unit across the view and by 2½ along it: 51 · 0.4890. Without the 2½ it would be 17.
    let rising = |at: At| 40.0 + 10.0 * beside(at) + 30.0 * f64::from(at.z);
    assert_eq!(shown(&rising, 6, 3.0, 1000.0), [25; 3]);
    // Slice 0 is black. Behind it the code is 50, and rises by 10 per unit across and along the
    // view: 63.75 · 0.7990. The light on slice 0 is 1.
    let dark = |at: At| f64::from(at.z) * (100.0 + 20.0 * beside(at));
    assert_eq!(shown(&dark, 2, 5.0, 1000.0), [51; 3]);
    // Slice 0 is above the floor of 40, but by less than counts. Behind it the code is 70, and
    // rises by 10 per unit across and 6 along the view: 89.25 · 0.6699.
    let faint = |at: At| if at.z == 0 { 40.0001 } else { 100.0 + 20.0 * beside(at) };
    assert_eq!(above(0.2, &faint, 2, 5.0, 1000.0), [60; 3]);
    // Slice 0 is flat, 1 is missing, and 2 rises by 20 across the view. The light is 1 for 1¼
    // samples, 0.3069 for the half sample behind the gap, and 0.9500 for ¾:
    // 127.5 · (0.4647 + 0.1184 · 0.3069 + 0.1304 · 0.9500) + 0.2865 · background.
    let gap = |at: At| [100.0, f64::NAN, 100.0 + 20.0 * beside(at)][at.z as usize];
    assert_eq!(shown(&gap, 3, 1.0, 1.0), [82, 85, 89]);
}

/// The red channel has a gradient across the view, the green one is flat.
#[test]
fn the_brightest_channel_is_lit() {
    let data = |green: f64| {
        let code = move |at: At| if at.channel == 0 { f64::from(at.x) } else { green };
        Data::new([11, 1, 1], code).with_channels(2)
    };
    let shown = |green, swap| {
        let data = data(green);
        let mut view = view(&data.info, Window::new(0.0, 10.0));
        view.volume = VolumeStyle { lighting: 1.0, ..solid() };
        if swap {
            view.channels.reverse();
        }
        pixel(&data, &view, front([4.0, 0.0, 0.0], 1.0))
    };
    assert_eq!(shown(8.0, false), [102, 204, 0]);
    assert_eq!(shown(2.0, false), [31, 16, 0]);
    // On a tie, the first in the list.
    assert_eq!(shown(4.0, false), [31, 31, 0]);
    assert_eq!(shown(4.0, true), [102, 102, 0]);
}

/// A wall across z. The outer rays meet it at 63.4 degrees: `cos = 1 / √5`.
#[test]
fn every_ray_of_a_perspective_view_has_its_own_direction() {
    let data = Data::new([15, 1, 8], |at| if at.z < 5 { 0.0 } else { 255.0 });
    let mut view = view(&data.info, PLAIN);
    view.volume = VolumeStyle {
        mode: VolumeMode::Surface,
        surface: 0.4,
        lighting: 1.0,
        ..VolumeStyle::default()
    };
    let camera = Camera::Volume(eye([7.0, 0.0, 1.5]));
    let picture = data.draw(&view, camera, [3, 1], 0);
    // 1 - 0.7 · 0.9996 · (1 - 0.4472) = 0.6132
    assert_eq!(row(&picture, 0), [Some(156), Some(255), Some(156)]);
}

// Step 8: several rays.

#[test]
fn nothing_gets_lost_between_two_rays() {
    // A pixel is 3 samples wide. The bright one is at the corner of the middle pixel.
    let data = Data::new([9, 9, 1], |at| if (at.x, at.y) == (3, 5) { 200.0 } else { 0.0 });
    let camera = Camera::Volume(front([4.0, 4.0, 0.0], 3.0));
    let picture = data.draw(&view(&data.info, PLAIN), camera, [3, 3], 0);
    let rows = [0, 1, 2].map(|y| row(&picture, y));
    assert_eq!(rows, [[Some(0); 3], [Some(0), Some(200), Some(0)], [Some(0); 3]]);

    // Pixels of 2 × 2 samples: the mean of 8 samples each.
    let data = Data::new([4, 2, 2], |at| f64::from(at.x * 4 + at.y * 20 + at.z * 100));
    let mut view = view(&data.info, PLAIN);
    view.volume.mode = VolumeMode::Mean;
    let picture = data.draw(&view, Camera::Volume(front([1.5, 0.5, 0.0], 2.0)), [2, 1], 0);
    assert_eq!(row(&picture, 0), [Some(62), Some(70)]);
}

/// A single bright sample, a speck. In a picture where it is a small part of a pixel it is as
/// bright as from near.
#[test]
fn a_speck_does_not_fade_from_afar() {
    let data =
        Data::new([24, 24, 3], |at| if [at.x, at.y, at.z] == [11, 13, 1] { 200.0 } else { 0.0 });
    let view = nearest(&view(&data.info, PLAIN));
    for width in [1.0, 1.5, 2.0, 3.0, 4.4, 8.0] {
        let camera = Camera::Volume(front([11.5, 11.5, 1.0], width));
        let picture = data.draw(&view, camera, [24, 24], 0);
        let greys = (0..24).flat_map(|y| row(&picture, y)).flatten();
        assert_eq!(greys.max(), Some(200), "{width} samples per pixel");
    }
}

/// Four rays in a pixel, two along column 0 and two along column 1. The window comes after the
/// projection, and so do the colours.
#[test]
fn a_projection_is_made_of_the_codes_on_all_rays() {
    let shown = |data: Data<fn(At) -> f64>, mode, window| {
        let view = nearest(&view(&data.info, window));
        let view = with(&view, VolumeStyle { mode, ..view.volume });
        pixel(&data, &view, front([0.5, 0.5, 0.0], 2.0))
    };
    // Each channel has its maximum on other rays.
    let data = |channels, code: fn(At) -> f64| Data::new([2, 2, 3], code).with_channels(channels);
    let apart = data(2, |at| if at.x == at.channel { 200.0 } else { 0.0 });
    assert_eq!(shown(apart, VolumeMode::Maximum, PLAIN), [200, 200, 0]);
    // The mean of 0 and 200 is the end of the window. That of black and white is 128.
    let halves = data(1, |at| f64::from(at.x) * 200.0);
    assert_eq!(shown(halves, VolumeMode::Mean, Window::new(0.0, 100.0)), [255; 3]);
    // Six planes of 0 and two of 80, because only one of three slices in column 1 has a value.
    let sparse = data(1, |at| match (at.x, at.z) {
        (0, _) => 0.0,
        (_, 1) => 80.0,
        _ => f64::NAN,
    });
    assert_eq!(shown(sparse, VolumeMode::Mean, PLAIN), [20; 3]);
}

/// A pixel is 2 units wide. Of four rays, one meets the bright sample. A single one would pass
/// between the samples.
#[test]
fn the_finest_sample_distance_decides_how_many_rays_there_are() {
    for spacing in [[1.0, 1.0, 1.0], [1.0, 1.0, 3.0], [1.0, 3.0, 1.0], [3.0, 1.0, 1.0]] {
        let bright = |at: At| if (at.x, at.y) == (1, 1) { 200.0 } else { 0.0 };
        let data = Data::new([2, 2, 1], bright).with_spacing(spacing);
        let [x, y, _] = spacing;
        let camera = front([x - 0.5, y - 0.5, 0.0], 2.0);
        assert_eq!(pixel(&data, &view(&data.info, PLAIN), camera), [200; 3], "{spacing:?}");
    }
}

/// A pixel is as wide as a sample of the level, which is 2 samples of level 0. So it has one ray, at
/// 1.3 in the level. A second one would be at 1.55, where the bright sample is.
#[test]
fn a_coarse_level_needs_fewer_rays() {
    let data = Data::new([8, 2, 2], |at| if at.x < 2 { 50.0 } else { 200.0 }).with_averages([2; 3]);
    let camera = Camera::Volume(front([3.1, 0.5, 0.5], 2.0));
    let picture = data.draw(&nearest(&view(&data.info, PLAIN)), camera, [1, 1], 1);
    assert_eq!(grey(&picture, 0, 0), Some(50));
}

/// The data covers the left half of the pixel. A projection leaves out the rays without a value.
#[test]
fn a_pixel_at_the_edge_is_partly_covered() {
    let data = Data::new([1, 2, 1], |_| 255.0);
    let plain = view(&data.info, PLAIN);
    for mode in MODES {
        let style = VolumeStyle { mode, ..solid() };
        let shown = pixel(&data, &with(&plain, style), front([0.5, 0.5, 0.0], 2.0));
        let is_matter = matches!(mode, VolumeMode::Composite | VolumeMode::Surface);
        assert_eq!(shown, if is_matter { [132, 136, 144] } else { [255; 3] }, "{mode:?}");
    }
}

/// The bright sample is under the centre of the pixel. Two rays pass it at half a sample.
#[test]
fn a_hair_more_than_two_samples_needs_no_third_ray() {
    let data = Data::new([5, 5, 1], |at| if (at.x, at.y) == (2, 2) { 200.0 } else { 0.0 });
    let view = view(&data.info, PLAIN);
    let shown = |width| pixel(&data, &view, front([2.0, 2.0, 0.0], width))[0];
    assert_eq!(shown(2.001), 50, "a half times a half");
    assert_eq!(shown(2.01), 200);
    assert_eq!(shown(1.001), 200, "one ray");
}

/// A pixel is 16 samples wide. Eight rays per side pass the columns 1, 3, 5 and so on.
#[test]
fn eight_rays_per_side_are_the_most() {
    let data = Data::new([16, 16, 1], |at| if at.x % 2 == 0 { 200.0 } else { 90.0 });
    let view = nearest(&view(&data.info, PLAIN));
    assert_eq!(pixel(&data, &view, front([7.5, 7.5, 0.0], 16.0)), [90; 3]);
}

// Labels in a volume.

/// The outline of a cube of size 1 has the area `|x| + |y| + |z|` of the direction it is
/// seen from. A ray that takes steps would miss its corners.
#[test]
fn every_ray_through_a_label_shows_it() {
    let data =
        Data::new([5; 3], |at| if [at.x, at.y, at.z] == [2; 3] { 1.0 } else { 0.0 }).labels();
    let view = view(&data.info, PLAIN);
    for direction in [[1.0, 1.0, 1.0], [-0.3, 0.8, 0.52], [0.0, 1.0, -0.2], [0.0, 0.0, 1.0]] {
        let direction = unit(direction);
        let orientation = DQuat::from_rotation_arc(DVec3::Z, direction);
        let camera = VolumeCamera { orientation, ..front([2.003, 2.004, 2.005], 0.02) };
        let picture = data.draw(&view, Camera::Volume(camera), [100, 100], 0);
        let covered = picture.pixels().iter().filter(|p| p[..3] != BACKGROUND.0).count();
        let area = f64::from(u32::try_from(covered).unwrap()) * 0.02 * 0.02;
        let expected = direction.abs().element_sum();
        assert!((area / expected - 1.0).abs() < 0.015, "{direction}: {area}, not {expected}");
    }
}

/// Label 2 is a sheet across z in slice 3, and label 1 is behind it.
#[test]
fn labels_have_their_colour_and_the_light_of_their_shape() {
    let data = Data::new([16, 3, 12], |at| match at.z {
        3 => 2.0,
        8.. => 1.0,
        _ => 0.0,
    })
    .labels();
    let plain = view(&data.info, PLAIN);
    let camera = front([7.5, 1.0, 2.5], 1.0);
    assert_eq!(pixel(&data, &plain, camera), TWO, "seen straight, the light is 1");
    // At an angle of 0.5: 1 - 0.7 · 0.6 · 0.9984 · (1 - 0.8776) = 0.9487. The slope of the
    // sheet's outline is ¼ per sample where the ray enters.
    assert_eq!(pixel(&data, &plain, turned(camera, 0.5)), [0, 242, 242]);
    // Nothing of this applies to labels.
    let style =
        VolumeStyle { mode: VolumeMode::Mean, density: 0.0, cut_faces: false, ..plain.volume };
    let mut other = with(&plain, style);
    other.channels[0].window = Some(Window::new(7.0, 8.0));
    other.channels[0].invert = true;
    assert_eq!(pixel(&data, &other, camera), TWO);
    // Cut open behind the sheet, only the block is left. Its surface is lit.
    let clipped = |from: f64| {
        let clip = [[0.0, 1.0], [0.0, 1.0], [from / 12.0, 1.0]];
        with(&plain, VolumeStyle { clip, ..plain.volume })
    };
    assert_eq!(pixel(&data, &clipped(4.0), camera), ONE);
    assert_ne!(pixel(&data, &clipped(4.0), turned(camera, 0.5)), ONE);
    // Cut open inside of the block, the cut is flat.
    assert_eq!(pixel(&data, &clipped(9.0), turned(camera, 0.5)), ONE);
    // From inside, too.
    assert_eq!(pixel(&data, &plain, eye([7.5, 1.0, 9.0])), ONE);
}

/// The outline of the label runs along the view, so any light would be dim.
#[test]
fn a_label_in_which_a_ray_starts_is_not_lit() {
    let data = Data::new([3, 1, 4], |at| if at.x == 0 { 0.0 } else { 1.0 }).labels();
    let mut view = view(&data.info, PLAIN);
    assert_eq!(pixel(&data, &view, front([1.0, 0.0, 0.0], 1.0)), ONE);
    assert_eq!(pixel(&data, &view, eye([1.0, 0.0, 1.2])), ONE);
    view.volume.clip[2] = [0.5, 1.0];
    assert_eq!(pixel(&data, &view, front([1.0, 0.0, 0.0], 1.0)), ONE);
}

/// Labels 0, 3, 2 and 1 around an edge, and rays at 45 degrees from 0 to 1 that pass it. They
/// are moved by `ε = 0.0019`, and a box counts if they stay in it for more than half of that.
#[test]
fn a_label_that_is_only_touched_is_not_shown() {
    let data = Data::new([2, 1, 2], |at| [[0.0, 3.0], [2.0, 1.0]][at.z as usize][at.x as usize]);
    let data = data.labels();
    let view = view(&data.info, PLAIN);
    let view = with(&view, VolumeStyle { lighting: 0.0, ..view.volume });
    let shown = |x: f64| pixel(&data, &view, turned(front([0.5 + x, 0.0, 0.5], 1.0), PI / 4.0));
    let color = |label| label_color(label).unwrap().0;
    assert_eq!(shown(-0.01), color(2));
    // Exactly through the edge the ray stays in label 2 for `ε`, so rounding does not decide.
    assert_eq!(shown(0.0), color(2));
    // In label 2 for 0.0007 of a sample, and in label 3 for as much.
    assert_eq!(shown(0.0012), color(1));
    assert_eq!(shown(0.0026), color(1));
    // In label 3 for 0.0011.
    assert_eq!(shown(0.0030), color(3));
    assert_eq!(shown(0.01), color(3));
}

/// The ray enters slice 0 from the side, just before slice 1. It is moved across `x`, but not along
/// `z`, which is its main axis. It starts in the first box that counts, so neither label is lit.
#[test]
fn a_ray_can_start_just_before_a_wall() {
    let data = Data::new([1, 1, 2], |at| f64::from(at.z + 1)).labels();
    let view = view(&data.info, PLAIN);
    let shown = |before_the_wall: f64| {
        let camera = front([-0.5019, 0.0, 0.5 - before_the_wall], 1.0);
        pixel(&data, &view, turned(camera, FRAC_PI_6))
    };
    let color = |label| label_color(label).unwrap().0;
    assert_eq!(shown(0.0100), color(1));
    // It stays in slice 0 for more than half of `ε`, and then for less.
    assert_eq!(shown(0.0015), color(1));
    assert_eq!(shown(0.0008), color(2));
}

/// Label 1 fills all but the first column and the first slice. Whether that column is empty or
/// another label makes no difference.
#[test]
fn the_light_of_a_label_comes_from_its_own_shape() {
    for beside in [0.0, 2.0] {
        let data = Data::new([4, 1, 3], |at| match (at.z, at.x) {
            (0, _) => 0.0,
            (_, 0) => beside,
            _ => 1.0,
        })
        .labels();
        let mut view = view(&data.info, PLAIN);
        let camera = front([1.0, 0.0, 0.0], 1.0);
        // The outline rises by ¼ to the right and by ½ along the ray, so `|g · v| = 0.8944`:
        // 1 - 0.7 · 0.6 · 0.9997 · 0.1056 = 0.9557.
        assert_eq!(pixel(&data, &view, camera), [244, 72, 57], "beside {beside}");
        // With slices 2 apart it rises by ¼ per unit along both: 1 - 0.7 · 0.6 · 0.9992 · 0.2929.
        let thick = data.with_spacing([1.0, 1.0, 2.0]);
        assert_eq!(pixel(&thick, &view, camera), [224, 66, 53], "beside {beside}");
        // Where the first column is cut away, it is not seen. The outline is flat.
        view.volume.clip[0] = [0.25, 1.0];
        assert_eq!(pixel(&thick, &view, camera), ONE, "beside {beside}");
    }
}

/// Slices are 50 times as far apart as the samples in them, and so are all samples of the level.
/// The outline rises by ½ per sample of the level. That is 0.01 per finest sample, so the light
/// has half of its effect.
#[test]
fn the_light_of_a_label_counts_in_finest_samples() {
    let data = Data::new([100, 50, 2], |at| f64::from(at.x))
        .with_averages([50, 50, 1])
        .with_spacing([1.0, 1.0, 50.0])
        .labels();
    let mut view = view(&data.info, PLAIN);
    view.volume.lighting = 1.0;
    // It enters column 1 in the middle of slice 0, at 45 degrees.
    let camera = Camera::Volume(turned(front([49.5, 24.5, 0.0], 1.0), FRAC_PI_4));
    let picture = data.draw(&view, camera, [1, 1], 1);
    // 1 - 0.7 · ½ · 0.2929 = 0.8975
    assert_eq!(color(&picture, 0, 0), [229, 67, 54]);
}

/// A pixel is 3 samples wide. Its centre is in label 2, and label 1 is beside it.
#[test]
fn labels_have_one_ray_per_pixel() {
    let data = Data::new([3, 3, 1], |at| if (at.x, at.y) == (1, 1) { 2.0 } else { 1.0 }).labels();
    assert_eq!(pixel(&data, &view(&data.info, PLAIN), front([1.0, 1.0, 0.0], 3.0)), TWO);
}

#[test]
fn a_label_volume_shows_its_first_visible_channel() {
    let data = Data::new([1, 1, 1], |at| f64::from(2 - at.channel)).with_channels(2).labels();
    let mut view = view(&data.info, PLAIN);
    assert_eq!(pixel(&data, &view, front([0.0; 3], 1.0)), TWO);
    view.channels.reverse();
    assert_eq!(pixel(&data, &view, front([0.0; 3], 1.0)), ONE);
}

#[test]
fn missing_labels_are_empty() {
    let mut data = Data::new([1, 1, 3], |at| [0.0, 9.0, 1.0][at.z as usize]).labels();
    data.info.no_data = Some(9.0);
    // One more than any 24 bits can hold, to see that no digit gets lost.
    let large = Data::new([1, 1, 1], |_| 16_777_217.0).labels();
    let view = view(&data.info, PLAIN);
    assert_eq!(pixel(&data, &view, front([0.0; 3], 1.0)), ONE);
    assert_eq!(pixel(&large, &view, front([0.0; 3], 1.0)), label_color(16_777_217).unwrap().0);
}

// Where things are.

/// A single bright sample in a turned, stretched and sheared grid appears where the camera
/// projects its world position.
#[test]
fn matter_appears_where_the_camera_projects_it() {
    let bright = [6, 9, 3];
    let mut data =
        Data::new([13, 17, 8], |at| if [at.x, at.y, at.z] == bright { 255.0 } else { 0.0 });
    let matrix = DMat3::from_rotation_x(0.4)
        * DMat3::from_cols(
            DVec3::new(-1.0, 0.0, 0.0),
            DVec3::new(0.2, 1.1, 0.0),
            DVec3::new(0.0, 0.3, 2.9),
        );
    let index_to_world = DAffine3::from_mat3_translation(matrix, DVec3::new(100.0, -40.0, 7.0));
    data.info.space = Space { index_to_world, unit: None, frame: SpaceFrame::Patient };
    let view = view(&data.info, PLAIN);
    let extent = Extent { logical: DVec2::new(200.0, 160.0), pixel_ratio: 1.0 };
    for (viewpoint, field_of_view) in [
        (Viewpoint::Front, None),
        (Viewpoint::Tilted, None),
        (Viewpoint::Tilted, Some(40.0)),
        (Viewpoint::Side, Some(25.0)),
    ] {
        let size = data.info.size();
        let fitted = VolumeCamera::fit(&data.info.space, size, extent, viewpoint, 1.0);
        let camera = VolumeCamera { field_of_view, ..fitted };
        let picture = data.draw(&view, Camera::Volume(camera), [200, 160], 0);
        let world = index_to_world.transform_point3(DVec3::from(bright.map(f64::from)));
        let (expected, _) = camera.project(extent, world).unwrap();
        let found = center_of_brightness(&picture);
        assert!(
            (found - expected).length() < 0.6,
            "{viewpoint:?} {field_of_view:?}: {found}, not {expected}"
        );
    }
}

fn center_of_brightness(picture: &Picture) -> DVec2 {
    let (mut sum, mut weight) = (DVec2::ZERO, 0.0);
    for (x, y) in (0..picture.size().y).flat_map(|y| (0..picture.size().x).map(move |x| (x, y))) {
        let [r, _, b] = color(picture, x, y);
        if r == b {
            sum += (DVec2::new(f64::from(x), f64::from(y)) + 0.5) * f64::from(r);
            weight += f64::from(r);
        }
    }
    sum / weight
}

/// Contract C47: the unit of the world does not change the picture.
#[test]
fn a_change_of_units_changes_nothing() {
    let draw = |unit: f64, mode| {
        let data = Data::new([9, 8, 7], noise).with_spacing([unit, unit * 1.3, unit * 2.1]);
        let view = view(&data.info, Window::new(30.0, 230.0));
        let view = with(&view, VolumeStyle { mode, density: 0.3, ..VolumeStyle::default() });
        let camera = front([4.0 * unit, 4.6 * unit, 6.3 * unit], 0.6 * unit);
        let orientation = DQuat::from_rotation_y(0.7) * DQuat::from_rotation_x(0.5);
        data.draw(&view, Camera::Volume(VolumeCamera { orientation, ..camera }), [32, 32], 0)
    };
    let rounding = Tolerance { limit: 1, outliers: 0.0, mean: 0.01 };
    for mode in MODES {
        let expected = draw(1.0, mode);
        for unit in [1e-9, 0.37, 1e6] {
            assert_matches("units", &expected, &draw(unit, mode), rounding);
        }
    }
}

/// The picture has 2 × 2 device pixels for one pixel of the camera.
#[test]
fn a_device_pixel_is_a_part_of_a_logical_one() {
    let data = Data::new([4, 2, 1], |at| f64::from(at.x + 4 * at.y) * 30.0);
    let view = view(&data.info, PLAIN);
    let extent = Extent { logical: DVec2::new(2.0, 1.0), pixel_ratio: 2.0 };
    let plane = PlaneCamera { normal: Axis::Z, center: DVec3::new(1.5, 0.5, 0.0), scale: 2.0 };
    for camera in [Camera::Plane(plane), Camera::Volume(front([1.5, 0.5, 0.0], 2.0))] {
        let (info, samples) = (&data.info, &data);
        let shot = lens_cpu::Shot {
            info,
            samples,
            view: &view,
            camera: &camera,
            extent,
            level: 0,
            background: BACKGROUND,
            pending: PENDING,
        };
        let picture = shot.render();
        assert_eq!(row(&picture, 0), [0, 30, 60, 90].map(Some));
        assert_eq!(row(&picture, 1), [120, 150, 180, 210].map(Some));
    }
}

#[test]
fn settings_outside_their_range_are_limited() {
    let data = Data::new([1, 1, 1], |_| 229.5);
    let plain = view(&data.info, PLAIN);
    let shown = |style| pixel(&data, &with(&plain, style), front([0.0; 3], 1.0));
    assert_eq!(shown(VolumeStyle { density: f64::NAN, ..solid() }), BACKGROUND.0);
    assert_eq!(shown(VolumeStyle { density: -1.0, ..solid() }), BACKGROUND.0);
    // 0.9 is below a floor of 0.999.
    assert_eq!(shown(VolumeStyle { floor: 5.0, ..solid() }), BACKGROUND.0);
    // Everything reaches a threshold of 0.
    let surface = VolumeStyle { mode: VolumeMode::Surface, surface: f64::NAN, ..solid() };
    assert_eq!(shown(surface), [230; 3]);
    // A box from nowhere to beyond the end is all there is.
    let clip = [[f64::NAN, 2.0], [-1.0, f64::INFINITY], [0.0, 1.0]];
    assert_eq!(shown(VolumeStyle { clip, ..solid() }), [230; 3]);

    let with_gamma = |gamma| {
        let mut view = with(&plain, solid());
        view.channels[0].gamma = gamma;
        pixel(&data, &view, front([0.0; 3], 1.0))
    };
    // 0.9 to the power of 1/8, of 20 and of 1.
    assert_eq!(with_gamma(100.0), [252; 3]);
    assert_eq!(with_gamma(0.01), [31; 3]);
    assert_eq!(with_gamma(f64::NAN), [230; 3]);
}

#[test]
fn each_time_has_its_own_volume() {
    let mut data = Data::new([1, 1, 1], |at| f64::from(at.time + 1) * 70.0);
    data.info.times = 2;
    let mut view = view(&data.info, PLAIN);
    view.time = 1;
    view.channels[0].color = ChannelColor::Solid(Rgb([255, 0, 0]));
    assert_eq!(pixel(&data, &view, front([0.0; 3], 1.0)), [140, 0, 0]);
}
