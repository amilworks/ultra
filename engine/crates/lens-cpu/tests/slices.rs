//! Slices whose pixels were worked out by hand, one test or more for every rule in
//! `docs/picture.md`.

mod common;

use common::{At, Data, PLAIN, color, grey, row};
use lens_core::{
    Axis, Semantics, Space, SpaceFrame, ValueScale, VoxelType, Window,
    camera::{Extent, PlaneCamera},
    color::{ColorMap, MARKS, Rgb, label_color},
    geometry::Convention,
    glam::{DAffine3, DMat3, DVec2, DVec3, UVec2},
    picture::Picture,
    view::{Camera, ChannelColor, ChannelView, Interpolation, Mixing, Projection, Slab, View},
};
use lens_cpu::Shot;
use lens_testkit::{BACKGROUND, PENDING, view};

/// Looks along z at the point (x, y), `scale` world units per pixel.
fn above(x: f64, y: f64, scale: f64) -> Camera {
    Camera::Plane(PlaneCamera { normal: Axis::Z, center: DVec3::new(x, y, 0.0), scale })
}

/// Looks along an axis at sample 0 of the other two, one sample per pixel.
fn across(normal: Axis) -> Camera {
    Camera::Plane(PlaneCamera { normal, center: DVec3::ZERO, scale: 1.0 })
}

/// A size or a place from its parts: to the right, down, and along the normal of a slice.
fn place<T: Copy>(normal: Axis, [right, down]: [T; 2], along: T) -> [T; 3] {
    let mut out = [along; 3];
    let [a, b] = normal.others().map(Axis::index);
    (out[a], out[b]) = (right, down);
    out
}

fn nearest(view: View) -> View {
    View { interpolation: Interpolation::Nearest, ..view }
}

fn some(greys: &[u8]) -> Vec<Option<u8>> {
    greys.iter().copied().map(Some).collect()
}

// Shared rules.

/// A pixel is ⅔ of a sample wide, so every third one has its centre on an edge. Spacings that
/// binary numbers cannot hold make rounding errors, and so do cameras that are a billionth of a
/// sample beside their place.
#[test]
fn a_position_on_an_edge_belongs_to_the_upper_sample() {
    let codes = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    let spacings = [1.0, 0.1, 0.3, 0.7, 1.1, 13.7];
    for (spacing, error) in spacings.into_iter().flat_map(|s| [-1e-9, 0.0, 1e-9].map(|e| (s, e))) {
        let mut data =
            Data::new([6, 1, 1], |at| codes[at.x as usize]).with_spacing([spacing, 1e3, 1.0]);
        let camera = above(2.5 + error, 0.0, spacing * 2.0 / 3.0);
        // Centres at 1/3, 1, 5/3, 7/3, 3, 11/3, 13/3, 5 and 17/3 samples from the left.
        let expected = [10, 20, 20, 30, 40, 40, 50, 60, 60];
        let view = nearest(view(&data.info, PLAIN));
        assert_eq!(row(&data.draw(&view, camera, [9, 1], 0), 0), some(&expected), "{spacing}");

        // Drawn from right to left, the upper sample is the one on the left.
        data.info.space.frame = SpaceFrame::Patient;
        let view = View { convention: Convention::Radiological, ..view };
        let mirrored = [60, 60, 50, 40, 40, 30, 20, 20, 10];
        assert_eq!(row(&data.draw(&view, camera, [9, 1], 0), 0), some(&mirrored), "{spacing}");
    }
}

/// `ε` is 0.0019 of a sample. What is nearer to an edge than that is on it, at the outer edges of
/// the data as well.
#[test]
fn a_hair_before_an_edge_is_on_it() {
    let data = Data::new([2, 1, 1], |at| f64::from(at.x + 1) * 10.0);
    let view = nearest(view(&data.info, PLAIN));
    let before = |edge: f64| {
        [0.00192, 0.00188].map(|distance| {
            grey(&data.draw(&view, above(edge - distance, 0.0, 0.3), [1, 1], 0), 0, 0)
        })
    };
    assert_eq!(before(-0.5), [None, Some(10)]);
    assert_eq!(before(0.5), [Some(10), Some(20)]);
    assert_eq!(before(1.5), [Some(20), None]);
}

/// Contract C55: codes 0 and 100 in a window from 40 to 60. Windowed first, the values
/// between would be grey.
#[test]
fn the_window_comes_after_interpolation() {
    let data = Data::new([2, 1, 1], |at| f64::from(at.x) * 100.0);
    let picture =
        data.draw(&view(&data.info, Window::new(40.0, 60.0)), above(0.5, 0.0, 0.25), [8, 1], 0);
    // Codes 0, 0, 12.5, 37.5, 62.5, 87.5, 100 and 100.
    assert_eq!(row(&picture, 0), some(&[0, 0, 0, 0, 255, 255, 255, 255]));
}

/// Contract C15.
#[test]
fn numbers_that_are_not_finite_or_enormous_are_missing() {
    let codes = [f64::NAN, f64::NEG_INFINITY, 0.0, 5.0, 10.0, f64::INFINITY];
    let data = Data::new([6, 1, 1], |at| codes[at.x as usize]);
    let view = nearest(view(&data.info, Window::new(0.0, 10.0)));
    let expected = [None, None, Some(0), Some(128), Some(255), None];
    assert_eq!(row(&data.draw(&view, above(2.5, 0.0, 1.0), [6, 1], 0), 0), expected);
    // The outermost numbers with 32 bits often stand for "no data".
    let codes = [f32::MIN, -3.4e38, -3.3e38, 3.3e38, 3.4e38, f32::MAX];
    let data = Data::new([6, 1, 1], |at| f64::from(codes[at.x as usize]));
    let expected = [None, None, Some(0), Some(255), None, None];
    assert_eq!(row(&data.draw(&view, above(2.5, 0.0, 1.0), [6, 1], 0), 0), expected);
}

/// Contract C15. Nobody may take it for a dark sample, or for the end of the data.
#[test]
fn a_place_without_a_value_has_a_colour_of_its_own() {
    let data = Data::new([2, 1, 1], |at| [f64::NAN, 0.0][at.x as usize]);
    let picture = data.draw(&view(&data.info, PLAIN), above(0.5, 0.0, 1.0), [4, 1], 0);
    let shown = [0, 1, 2, 3].map(|x| color(&picture, x, 0));
    assert_eq!(shown, [BACKGROUND.0, PENDING.0, [0; 3], BACKGROUND.0]);
}

/// Contract C16.
#[test]
fn the_code_for_no_data_is_missing() {
    let codes = [98.0, 99.0, 100.0];
    let mut data = Data::new([3, 1, 1], |at| codes[at.x as usize]);
    data.info.no_data = Some(99.0);
    let picture = data.draw(&view(&data.info, PLAIN), above(1.0, 0.0, 1.0), [3, 1], 0);
    assert_eq!(row(&picture, 0), [Some(98), None, Some(100)]);
}

/// A file with 32 bits per sample cannot hold -9999.1. It has the nearest number, -9999.0996.
/// Whole numbers are not rounded: no sample has the code 98.6.
#[test]
fn the_code_for_no_data_is_as_exact_as_the_samples() {
    let codes = [-9999.1_f32, 98.0, 99.0];
    let mut data = Data::new([3, 1, 1], |at| f64::from(codes[at.x as usize]));
    let mut shown = |voxel, no_data| {
        (data.info.voxel, data.info.no_data) = (voxel, Some(no_data));
        row(&data.draw(&view(&data.info, PLAIN), above(1.0, 0.0, 1.0), [3, 1], 0), 0)
    };
    assert_eq!(shown(VoxelType::F32, -9999.1), [None, Some(98), Some(99)]);
    assert_eq!(shown(VoxelType::F32, 98.6), [Some(0), Some(98), Some(99)]);
    assert_eq!(shown(VoxelType::I16, 98.6), [Some(0), Some(98), Some(99)]);
    assert_eq!(shown(VoxelType::I16, 98.0), [Some(0), None, Some(99)]);
}

/// Four pixels, each the average of 2 × 2 samples.
#[test]
fn an_average_needs_a_value_for_half_of_its_weight() {
    const NONE: f64 = f64::NAN;
    let codes = [
        [10.0, 20.0, 10.0, NONE, NONE, NONE, NONE, NONE],
        [60.0, NONE, NONE, 50.0, NONE, 50.0, NONE, NONE],
    ];
    let data = Data::new([8, 2, 1], |at| codes[at.y as usize][at.x as usize]);
    let picture = data.draw(&view(&data.info, PLAIN), above(3.5, 0.5, 2.0), [4, 1], 0);
    assert_eq!(row(&picture, 0), [Some(30), Some(30), None, None]);
}

/// Contract C9.
#[test]
fn higher_physical_values_are_brighter_whatever_the_slope() {
    let codes = [10.0, 20.0, 30.0, 40.0];
    let mut data = Data::new([4, 1, 1], |at| codes[at.x as usize]);
    let mut greys = |slope, intercept, window, invert| {
        data.info.channels[0].scale = ValueScale::new(slope, intercept).unwrap();
        let mut view = view(&data.info, window);
        view.channels[0].invert = invert;
        row(&data.draw(&view, above(1.5, 0.0, 1.0), [4, 1], 0), 0)
    };
    // Physical 10, 30, 50, 70.
    assert_eq!(greys(2.0, -10.0, Window::new(10.0, 70.0), false), some(&[0, 85, 170, 255]));
    // Physical 80, 60, 40, 20.
    assert_eq!(greys(-2.0, 100.0, Window::new(20.0, 80.0), false), some(&[255, 170, 85, 0]));
    assert_eq!(greys(-2.0, 100.0, Window::new(20.0, 80.0), true), some(&[0, 85, 170, 255]));
}

/// 0.4 of a component of 1 is not 0, and twice as much is 1.
#[test]
fn a_colour_of_its_own_is_not_rounded() {
    let data = Data::new([1, 1, 1], |_| 40.0).with_channels(2);
    let mut view = view(&data.info, Window::new(0.0, 100.0));
    for channel in &mut view.channels {
        channel.color = ChannelColor::Solid(Rgb([1, 2, 3]));
    }
    let picture = data.draw(&view, above(0.0, 0.0, 1.0), [1, 1], 0);
    // Twice 0.4, 0.8 and 1.2.
    assert_eq!(color(&picture, 0, 0), [1, 2, 2]);
}

/// Contract C10: gamma, then inversion, then the colour.
#[test]
fn tone_has_an_order() {
    let data = Data::new([2, 1, 1], |at| if at.x == 0 { 16.0 } else { 100.0 });
    let mut view = view(&data.info, Window::new(0.0, 100.0));
    let camera = above(0.5, 0.0, 1.0);
    view.channels[0].gamma = 2.0;
    // The root of 0.16 is 0.4.
    assert_eq!(row(&data.draw(&view, camera, [2, 1], 0), 0), some(&[102, 255]));
    view.channels[0].invert = true;
    assert_eq!(row(&data.draw(&view, camera, [2, 1], 0), 0), some(&[153, 0]));
    view.channels[0].color = ChannelColor::Map(ColorMap::Viridis);
    let first_of_viridis = [68, 1, 84];
    assert_eq!(color(&data.draw(&view, camera, [2, 1], 0), 1, 0), first_of_viridis);
}

/// It is put in order, and dark and bright change places. So gamma acts from the low end.
#[test]
fn a_window_that_runs_backwards_is_an_inverted_one() {
    let codes = [0.0, 16.0, 100.0];
    let data = Data::new([3, 1, 1], |at| codes[at.x as usize]);
    let mut view = view(&data.info, Window { low: 100.0, high: 0.0 });
    view.channels[0].gamma = 2.0;
    let mut greys = |invert| {
        view.channels[0].invert = invert;
        row(&data.draw(&view, above(1.0, 0.0, 1.0), [3, 1], 0), 0)
    };
    // 1 - √0.16 = 0.6. From the other end it would be √0.84, which is 234.
    assert_eq!(greys(false), some(&[255, 153, 0]));
    assert_eq!(greys(true), some(&[0, 102, 255]), "inverted twice");
}

#[test]
fn colours_are_linear_between_the_entries_of_a_table() {
    let data = Data::new([1, 1, 1], |_| 467.0);
    let mut view = view(&data.info, Window::new(0.0, 510.0));
    view.channels[0].color = ChannelColor::Map(ColorMap::Inferno);
    let picture = data.draw(&view, above(0.0, 0.0, 1.0), [1, 1], 0);
    // Half way between entry 233, (244, 221, 79), and entry 234, (244, 223, 83).
    assert_eq!(color(&picture, 0, 0), [244, 222, 81]);
}

/// Contract C26: two channels of the same colour at half brightness tell the two apart, and
/// adding works on code values.
#[test]
fn channels_add_up_or_the_larger_component_wins() {
    let data = Data::new([1, 1, 1], |_| 50.0).with_channels(2);
    let mut view = view(&data.info, Window::new(0.0, 100.0));
    let mut mixed = |colors: [[u8; 3]; 2], mixing| {
        for (channel, color) in view.channels.iter_mut().zip(colors) {
            channel.color = ChannelColor::Solid(Rgb(color));
        }
        view.mixing = mixing;
        color(&data.draw(&view, above(0.0, 0.0, 1.0), [1, 1], 0), 0, 0)
    };
    assert_eq!(mixed([[255, 0, 0], [255, 0, 0]], Mixing::Add), [255, 0, 0]);
    assert_eq!(mixed([[255, 0, 0], [255, 0, 0]], Mixing::Maximum), [128, 0, 0]);
    assert_eq!(mixed([[200, 40, 0], [100, 60, 20]], Mixing::Add), [150, 50, 10]);
    assert_eq!(mixed([[200, 40, 0], [100, 60, 20]], Mixing::Maximum), [100, 30, 10]);
}

#[test]
fn a_missing_channel_takes_no_part() {
    let codes = [[f64::NAN, 100.0, f64::NAN], [60.0, 60.0, f64::NAN]];
    let data =
        Data::new([3, 1, 1], |at| codes[at.channel as usize][at.x as usize]).with_channels(2);
    let mut view = view(&data.info, PLAIN);
    // An inverted channel shows its darkest code brightest. Nothing is not its darkest code.
    view.channels[0].invert = true;
    let picture = data.draw(&view, above(1.0, 0.0, 1.0), [3, 1], 0);
    assert_eq!([0, 1, 2].map(|x| color(&picture, x, 0)), [[0, 60, 0], [155, 60, 0], PENDING.0]);
}

/// Contract C25: channels count from 0, and each keeps its colour whatever the order.
#[test]
fn channels_are_shown_by_number() {
    let data = Data::new([1, 1, 1], |at| f64::from(at.channel + 1) * 50.0).with_channels(3);
    let mut view = view(&data.info, PLAIN);
    let shown = |channel, color| ChannelView {
        channel,
        color: ChannelColor::Solid(Rgb(color)),
        ..view.channels[0]
    };
    view.channels = vec![shown(2, [255, 0, 0]), shown(0, [0, 0, 255])];
    let picture = data.draw(&view, above(0.0, 0.0, 1.0), [1, 1], 0);
    assert_eq!(color(&picture, 0, 0), [150, 0, 50]);
}

/// Contract C11, and what is less than 0.0019 below a half, as a half can be after rounding errors.
#[test]
fn halves_are_rounded_up() {
    let shown = |codes: [f64; 3], window| {
        let data = Data::new([3, 1, 1], |at| codes[at.x as usize]);
        row(&data.draw(&view(&data.info, window), above(1.0, 0.0, 1.0), [3, 1], 0), 0)
    };
    assert_eq!(shown([10.0, 65.0, 120.0], Window::new(10.0, 120.0)), some(&[0, 128, 255]));
    assert_eq!(shown([10.4975, 10.4985, 10.5], PLAIN), some(&[10, 11, 11]));
}

/// Contracts C18 and C23. The slices before and behind the focus have another label.
#[test]
fn labels_keep_their_colours_at_every_zoom() {
    let labels = [0, 1, 1, 2, 1, 512];
    let data =
        Data::new([6, 6, 3], |at| f64::from(if at.z == 1 { labels[at.x as usize] } else { 9 }))
            .labels();
    let mut view = view(&data.info, PLAIN);
    // Nothing of this applies to labels.
    view.slab = Slab::of(3, Projection::Mean);
    view.channels[0].gamma = 3.0;
    view.channels[0].invert = true;
    let (empty, one, two) = ([0, 0, 0], [255, 75, 60], label_color(2).unwrap().0);
    let shown = |camera, width: u32| {
        let picture = data.draw(&view, camera, [width, 1], 0);
        (0..width).map(|x| color(&picture, x, 0)).collect::<Vec<_>>()
    };
    // Two pixels for a sample. Labels 1 and 512 share a colour.
    let enlarged = [empty, empty, one, one, one, one, two, two, one, one, one, one];
    assert_eq!(shown(above(2.5, 2.5, 0.5), 12), enlarged);
    // One pixel for three samples shows the middle one.
    assert_eq!(shown(above(2.5, 2.5, 3.0), 2), [one, one]);
    // One pixel for two samples: its centre is on an edge, so the upper one.
    assert_eq!(shown(above(2.5, 2.5, 2.0), 3), [one, two, one]);
}

#[test]
fn labels_come_from_the_first_visible_channel_and_can_be_missing() {
    let codes = [[1.0, 9.0, 0.0], [2.0, 2.0, 2.0]];
    let data = Data::new([3, 1, 1], |at| codes[at.channel as usize][at.x as usize])
        .with_channels(2)
        .labels();
    let mut data = data;
    data.info.no_data = Some(9.0);
    let picture = data.draw(&view(&data.info, PLAIN), above(1.0, 0.0, 1.0), [3, 1], 0);
    let shown = [0, 1, 2].map(|x| color(&picture, x, 0));
    assert_eq!(shown, [[255, 75, 60], PENDING.0, [0, 0, 0]]);
}

/// Contract C16. The samples have it as the number with the same 32 bits.
#[test]
fn a_label_below_0_can_stand_for_no_data() {
    let codes = [0.0, 4_294_957_297.0, 1.0];
    let mut data = Data::new([3, 1, 1], |at| codes[at.x as usize]).labels();
    data.info.no_data = Some(-9999.0);
    let picture = data.draw(&view(&data.info, PLAIN), above(1.0, 0.0, 1.0), [3, 1], 0);
    let shown = [0, 1, 2].map(|x| color(&picture, x, 0));
    assert_eq!(shown, [[0, 0, 0], PENDING.0, [255, 75, 60]]);
}

/// -1 is the label 2³² - 1, as for files with labels of 32 bits.
#[test]
fn negative_labels_have_colours_too() {
    let mut data = Data::new([3, 1, 1], |at| f64::from(at.x) - 2.0).labels();
    data.info.voxel = VoxelType::I16;
    let picture = data.draw(&view(&data.info, PLAIN), above(1.0, 0.0, 1.0), [3, 1], 0);
    let shown = [0, 1, 2].map(|x| color(&picture, x, 0));
    let color = |label| label_color(label).unwrap().0;
    assert_eq!(shown, [color(u32::MAX - 1), color(u32::MAX), [0, 0, 0]]);
}

/// One window for the three: 32 768 of 65 535 is a hair above one half.
#[test]
fn colour_pictures_show_red_green_and_blue() {
    let codes = [65_535.0, 32_768.0, 0.0, 65_535.0];
    let mut data = Data::new([1, 1, 2], |at| codes[at.channel as usize] / f64::from(at.z + 1));
    data.info.channels = vec![Default::default(); 4];
    data.info.semantics = Semantics::Rgb;
    data.info.voxel = VoxelType::U16;
    let mut view = view(&data.info, PLAIN);
    // Of what is said about channels only the window applies to colour pictures, and it is that
    // of all. The fourth channel is no colour.
    view.channels.truncate(1);
    view.channels[0].window = Some(Window::new(0.0, 65_535.0));
    view.channels[0].invert = true;
    view.mixing = Mixing::Maximum;
    view.focus.z = 0.0;
    let camera = above(0.0, 0.0, 1.0);
    assert_eq!(color(&data.draw(&view, camera, [1, 1], 0), 0, 0), [255, 128, 0]);
    let mut brighter = view.clone();
    brighter.channels[0].window = Some(Window::new(0.0, 40_960.0));
    assert_eq!(color(&data.draw(&brighter, camera, [1, 1], 0), 0, 0), [255, 204, 0]);
    // A slab is always an average, here of the full and the halved colour.
    view.slab = Slab::of(2, Projection::Maximum);
    assert_eq!(color(&data.draw(&view, camera, [1, 1], 0), 0, 0), [191, 96, 0]);
}

// "A slice", step 1.

/// A pixel is ¾ of a sample. The second centre lies on the left edge of the data, which
/// belongs to it, the sixth on the right edge, which does not.
#[test]
fn a_picture_ends_at_the_outer_edges_of_the_data() {
    for spacing in [1.0, 0.1, 0.3, 0.7, 1.1] {
        let data =
            Data::new([3, 1, 1], |at| f64::from(at.x + 1) * 20.0).with_spacing([spacing, 1e3, 1.0]);
        let camera = above(1.0, 0.0, 0.75 * spacing);
        // Positions -1.25, -0.5, 0.25, 1, 1.75, 2.5 and 3.25.
        let boxes = [None, Some(20), Some(20), Some(40), Some(60), None, None];
        let plain = view(&data.info, PLAIN);
        assert_eq!(row(&data.draw(&nearest(plain.clone()), camera, [7, 1], 0), 0), boxes);
        // Between the last centre and the edge, only the last sample exists.
        let linear = [None, Some(20), Some(25), Some(40), Some(55), None, None];
        assert_eq!(row(&data.draw(&plain, camera, [7, 1], 0), 0), linear, "{spacing}");
    }
}

#[test]
fn a_picture_ends_on_all_four_sides() {
    let data = Data::new([2, 2, 1], |at| f64::from(1 + at.x + 2 * at.y) * 10.0);
    let picture = data.draw(&view(&data.info, PLAIN), above(0.5, 0.5, 1.0), [4, 4], 0);
    let beside = [None; 4];
    let inside = [[None, Some(10), Some(20), None], [None, Some(30), Some(40), None]];
    assert_eq!([0, 1, 2, 3].map(|y| row(&picture, y)), [beside, inside[0], inside[1], beside]);
}

// Step 2.

#[test]
fn slabs_combine_the_slices_around_the_focus() {
    let codes = [5.0, 80.0, 30.0, 10.0, 60.0, 20.0, 90.0, 40.0];
    let data = Data::new([1, 1, 8], |at| codes[at.z as usize]);
    let mut view = view(&data.info, PLAIN);
    let mut greys = |focus: f64, slices: u32| {
        view.focus.z = focus;
        [Projection::Maximum, Projection::Minimum, Projection::Mean].map(|projection| {
            view.slab = Slab::of(slices, projection);
            grey(&data.draw(&view, above(0.0, 0.0, 1.0), [1, 1], 0), 0, 0).unwrap()
        })
    };
    assert_eq!(greys(3.0, 1), [10, 10, 10]);
    assert_eq!(greys(3.0, 2), [60, 10, 35], "slices 3 and 4");
    assert_eq!(greys(3.0, 3), [60, 10, 33], "slices 2 to 4");
    assert_eq!(greys(3.0, 4), [60, 10, 30], "slices 2 to 5");
    assert_eq!(greys(3.0, 5), [80, 10, 40], "slices 1 to 5");
    // Cut off at the ends of the stack.
    assert_eq!(greys(7.0, 4), [90, 40, 65], "slices 6 and 7");
    assert_eq!(greys(0.0, 4), [80, 5, 38], "slices 0 to 2");
    assert_eq!(greys(3.0, 100), [90, 5, 42], "all of them");
    // The focus slice is the nearest one, and an edge belongs to the upper one.
    assert_eq!(greys(2.4, 1), [30; 3]);
    assert_eq!(greys(2.5, 1), [10; 3]);
    assert_eq!(greys(-0.5, 1), [5; 3]);
    assert_eq!(greys(7.5, 1), [40; 3]);
}

/// With a negative slope the largest physical value is the smallest code.
#[test]
fn projections_find_extremes_of_the_physical_value() {
    let mut data = Data::new([1, 1, 3], |at| f64::from(at.z + 1) * 50.0);
    data.info.channels[0].scale = ValueScale::new(-1.0, 255.0).unwrap();
    let mut view = view(&data.info, PLAIN);
    let mut project = |projection, window, invert| {
        view.slab = Slab::of(9, projection);
        (view.channels[0].window, view.channels[0].invert) = (Some(window), invert);
        grey(&data.draw(&view, above(0.0, 0.0, 1.0), [1, 1], 0), 0, 0)
    };
    assert_eq!(project(Projection::Maximum, PLAIN, false), Some(205));
    assert_eq!(project(Projection::Minimum, PLAIN, false), Some(105));
    assert_eq!(project(Projection::Mean, PLAIN, false), Some(155));
    // The direction of the window plays no part.
    let backwards = Window { low: 255.0, high: 0.0 };
    for (window, invert) in [(PLAIN, true), (backwards, false)] {
        assert_eq!(project(Projection::Maximum, window, invert), Some(50));
        assert_eq!(project(Projection::Minimum, window, invert), Some(150));
    }
}

/// Above 15 are half of the first slice, all of the second and nothing of the third.
#[test]
fn a_slab_combines_what_lies_above_a_threshold_in_each_slice() {
    let codes = [[10.0, 90.0], [16.0, 200.0], [15.0, 0.0]];
    let mut data = Data::new([2, 1, 3], |at| codes[at.z as usize][at.x as usize])
        .with_spacing([1.0, 1e3, 1.0]);
    let project = |data: &Data<_>, threshold: f64| {
        let mut view = view(&data.info, Window::new(threshold, threshold));
        [Projection::Maximum, Projection::Minimum, Projection::Mean].map(|projection| {
            view.slab = Slab::of(9, projection);
            grey(&data.draw(&view, above(0.5, 0.0, 2.0), [1, 1], 0), 0, 0).unwrap()
        })
    };
    assert_eq!(project(&data, 15.0), [255, 0, 128]);
    // With falling values, above 241 are the 10 of the first slice and the 0 of the third.
    data.info.channels[0].scale = ValueScale::new(-1.0, 255.0).unwrap();
    assert_eq!(project(&data, 241.0), [128, 0, 85]);
}

/// Samples of the coarse level are 2 slices thick, the last one half outside the data. The same
/// along every axis.
#[test]
fn a_slab_weighs_coarse_slices_by_their_overlap() {
    for normal in Axis::ALL {
        let data = Data::new(place(normal, [1, 1], 5), |at| f64::from(at.along(normal) + 1) * 30.0)
            .with_averages(place(normal, [1, 1], 2));
        let mut view = view(&data.info, PLAIN);
        let mut greys = |focus: f64, slices: u32| {
            view.focus[normal.index()] = focus;
            [Projection::Maximum, Projection::Minimum, Projection::Mean].map(|projection| {
                view.slab = Slab { slices: place(normal, [4, 1], slices).into(), projection };
                grey(&data.draw(&view, across(normal), [1, 1], 1), 0, 0).unwrap()
            })
        };
        // Slices 2 to 4: all of the second coarse sample and the inner half of the third.
        assert_eq!(greys(3.0, 3), [90, 60, 70], "{normal:?}");
        // Slices 1 to 3: half of the first and all of the second. The third is only touched.
        assert_eq!(greys(2.0, 3), [60, 30, 50], "{normal:?}");
        // Slices 0 to 4: the third counts half as much as the others.
        assert_eq!(greys(2.0, 5), [90, 30, 54], "{normal:?}");
        // Slices 3 to 6, and there are only 3 and 4: half of the second and half of the third.
        assert_eq!(greys(4.0, 4), [90, 60, 75], "{normal:?}");
    }
}

/// Offsets in files are rounded. Slices 2 and 3 are the second coarse sample, whose edges are
/// beside theirs. `ε` counts in coarse samples, which are 2 slices thick.
#[test]
fn a_coarse_slice_that_is_only_touched_takes_no_part() {
    let shown = |beside: f64| {
        let data = Data::new([1, 1, 6], |at| [200.0, 100.0, 220.0][at.z as usize]).with_level(
            [1, 1, 3],
            [1.0, 1.0, 2.0],
            [0.0, 0.0, 0.5 + beside],
        );
        let mut view = view(&data.info, PLAIN);
        view.slab = Slab::of(2, Projection::Maximum);
        view.focus.z = 2.0;
        grey(&data.draw(&view, above(0.0, 0.0, 1.0), [1, 1], 1), 0, 0)
    };
    assert_eq!([-0.003, -1e-9, 0.0, 1e-9, 0.003].map(shown), [Some(100); 5]);
    // 0.0025 of the last sample, and of the first.
    assert_eq!([-0.005, 0.005].map(shown), [Some(220), Some(200)]);
}

/// The level has slices 0, 2, 4 and 6. Slice 1 is as near to the first as to the second. It
/// shows the second one, and no projection of both.
#[test]
fn one_slice_shows_one_slice_of_a_coarse_level() {
    let codes = [200.0, 100.0, 150.0, 50.0];
    let data = Data::new([1, 1, 7], |at| codes[at.z as usize]).with_level(
        [1, 1, 4],
        [1.0, 1.0, 2.0],
        [0.0; 3],
    );
    let mut view = view(&data.info, PLAIN);
    for projection in [Projection::Maximum, Projection::Minimum, Projection::Mean] {
        view.slab = Slab::of(1, projection);
        let shown = (0..7).map(|z| {
            view.focus.z = f64::from(z);
            grey(&data.draw(&view, above(0.0, 0.0, 1.0), [1, 1], 1), 0, 0)
        });
        assert_eq!(shown.collect::<Vec<_>>(), some(&[200, 100, 100, 150, 150, 50, 50]));
    }
}

/// Contract C42, fixture 1: a level that keeps planes 1, 4 and 7 of 9. The same along every axis.
#[test]
fn a_coarse_level_shows_the_slice_that_covers_the_focus() {
    for normal in Axis::ALL {
        let code = |at: At| f64::from([1, 4, 7][at.along(normal) as usize]) * 10.0;
        let data = Data::new(place(normal, [1, 1], 9), code).with_level(
            place(normal, [1, 1], 3),
            place(normal, [1.0, 1.0], 3.0),
            place(normal, [0.0, 0.0], 1.0),
        );
        let mut view = view(&data.info, PLAIN);
        let shown = (0..9).map(|focus| {
            view.focus[normal.index()] = f64::from(focus);
            grey(&data.draw(&view, across(normal), [1, 1], 1), 0, 0)
        });
        let expected = some(&[10, 10, 10, 40, 40, 40, 70, 70, 70]);
        assert_eq!(shown.collect::<Vec<_>>(), expected, "{normal:?}");
    }
}

/// Contract C42, fixture 2: a level with planes 2, 4 and 6 of 9.
#[test]
fn a_level_without_a_sample_at_the_focus_shows_nothing() {
    let data = Data::new([1, 1, 9], |at| f64::from(at.z + 1) * 20.0).with_level(
        [1, 1, 3],
        [1.0, 1.0, 2.0],
        [0.0, 0.0, 2.0],
    );
    let mut view = view(&data.info, PLAIN);
    let shown = [0, 1, 3, 7, 8].map(|z| {
        view.focus.z = f64::from(z);
        grey(&data.draw(&view, above(0.0, 0.0, 1.0), [1, 1], 1), 0, 0)
    });
    assert_eq!(shown, [None, Some(20), Some(40), Some(60), None]);
}

// Step 3.

/// Contract C45: which axes run to the right and down, and that nothing is turned.
#[test]
fn at_full_size_every_pixel_is_one_sample() {
    let data = Data::new([4, 3, 2], |at| f64::from(at.x + 4 * at.y + 12 * at.z) * 10.0);
    let mut view = view(&data.info, PLAIN);
    view.focus = DVec3::new(3.0, 2.0, 1.0);
    for interpolation in [Interpolation::Nearest, Interpolation::Linear] {
        view.interpolation = interpolation;
        let rows = |normal, width, height| {
            let camera = PlaneCamera { normal, center: DVec3::new(1.5, 1.0, 0.5), scale: 1.0 };
            let picture = data.draw(&view, Camera::Plane(camera), [width, height], 0);
            (0..height).flat_map(|y| row(&picture, y)).map(Option::unwrap).collect::<Vec<_>>()
        };
        let across_z = [120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230];
        assert_eq!(rows(Axis::Z, 4, 3), across_z, "x runs right, y down");
        assert_eq!(rows(Axis::Y, 4, 2), [80, 90, 100, 110, 200, 210, 220, 230], "x and z");
        assert_eq!(rows(Axis::X, 3, 2), [30, 70, 110, 150, 190, 230], "y and z");
    }
}

/// Samples of the level cover 2 samples to the right and 3 down, seen along every axis.
#[test]
fn a_level_can_be_coarser_down_than_across() {
    for normal in Axis::ALL {
        let [right, down] = normal.others();
        let code = move |at: At| f64::from(1 + at.along(right) + 3 * at.along(down)) * 10.0;
        let data =
            Data::new(place(normal, [6, 6], 1), code).with_averages(place(normal, [2, 3], 1));
        let center = DVec3::from(place(normal, [2.5, 2.5], 0.0));
        let camera = Camera::Plane(PlaneCamera { normal, center, scale: 1.0 });
        let picture = data.draw(&nearest(view(&data.info, PLAIN)), camera, [6, 6], 1);
        for y in 0..6 {
            let expected = if y < 3 { [10, 10, 20, 20, 30, 30] } else { [40, 40, 50, 50, 60, 60] };
            assert_eq!(row(&picture, y), some(&expected), "{normal:?}, row {y}");
        }
    }
}

/// Contract C35: sample 1 of 4 covers the second quarter, and C18: nothing in between.
#[test]
fn enlarged_samples_are_boxes_or_ramps() {
    let codes = [0.0, 80.0, 160.0, 40.0];
    let data = Data::new([4, 1, 1], |at| codes[at.x as usize]);
    let plain = view(&data.info, PLAIN);
    let camera = above(1.5, 0.0, 0.25);
    let boxes = [0, 0, 0, 0, 80, 80, 80, 80, 160, 160, 160, 160, 40, 40, 40, 40];
    assert_eq!(row(&data.draw(&nearest(plain.clone()), camera, [16, 1], 0), 0), some(&boxes));
    // Centres at 1/8, 3/8, 5/8 and 7/8 of the way from one sample to the next.
    let ramps = [0, 0, 10, 30, 50, 70, 90, 110, 130, 150, 145, 115, 85, 55, 40, 40];
    assert_eq!(row(&data.draw(&plain, camera, [16, 1], 0), 0), some(&ramps));
}

/// A pixel of 1½ samples: 0 and half of 60, half of 60 and 120, and so on.
#[test]
fn a_reduced_slice_shows_the_average_of_the_area() {
    let codes = [0.0, 60.0, 120.0, 30.0, 90.0, 240.0];
    let mut data = Data::new([6, 1, 1], |at| codes[at.x as usize]).with_spacing([1.0, 1e3, 1.0]);
    data.info.space.frame = SpaceFrame::Patient;
    let stored = view(&data.info, PLAIN);
    let mirrored = View { convention: Convention::Radiological, ..stored.clone() };
    let camera = above(2.5, 0.0, 1.5);
    for (view, expected) in [(stored, [20, 100, 50, 190]), (mirrored, [190, 50, 100, 20])] {
        assert_eq!(row(&data.draw(&view, camera, [4, 1], 0), 0), some(&expected));
        assert_eq!(row(&data.draw(&nearest(view), camera, [4, 1], 0), 0), some(&expected));
    }
}

/// Contract C19. There are four samples under each pixel. The averages of their codes would say 1, 1, 0
/// and 0.
#[test]
fn a_pixel_shows_which_part_of_it_lies_above_a_threshold() {
    const NONE: f64 = f64::NAN;
    let codes = [
        [10.0, 90.0, 16.0, 99.0, 0.0, 15.0, 16.0, 0.0],
        [15.0, 12.0, 30.0, 20.0, 15.0, 15.0, 0.0, 16.0],
    ];
    let mut data = Data::new([8, 2, 1], |at| codes[at.y as usize][at.x as usize]);
    let camera = above(3.5, 0.5, 2.0);
    // What lies on the threshold is not above it.
    let above_15 = view(&data.info, Window::new(15.0, 15.0));
    assert_eq!(row(&data.draw(&above_15, camera, [4, 1], 0), 0), some(&[64, 255, 0, 128]));
    let mut dark = above_15.clone();
    dark.channels[0].invert = true;
    assert_eq!(row(&data.draw(&dark, camera, [4, 1], 0), 0), some(&[191, 0, 255, 128]));
    // With these values the codes below 15 are above it.
    data.info.channels[0].scale = ValueScale::new(-1.0, 100.0).unwrap();
    let above_85 = view(&data.info, Window::new(85.0, 85.0));
    assert_eq!(row(&data.draw(&above_85, camera, [4, 1], 0), 0), some(&[128, 0, 64, 128]));

    // What is missing is neither above nor below.
    let codes = [[NONE, 90.0, NONE, 90.0, NONE, 90.0], [15.0, 12.0, NONE, 90.0, NONE, NONE]];
    let data = Data::new([6, 2, 1], |at| codes[at.y as usize][at.x as usize]);
    let picture = data.draw(&above_15, above(2.5, 0.5, 2.0), [3, 1], 0);
    assert_eq!(row(&picture, 0), [Some(85), Some(255), None]);
}

/// The outline of an enlarged sample is as soft as the ramp between it and the next one.
#[test]
fn smoothing_softens_the_outline_of_what_lies_above_a_threshold() {
    let data = Data::new([2, 1, 1], |at| f64::from(at.x) * 100.0);
    let view = view(&data.info, Window::new(10.0, 10.0));
    let camera = above(0.5, 0.0, 0.25);
    let picture = data.draw(&view, camera, [8, 1], 0);
    assert_eq!(row(&picture, 0), some(&[0, 0, 32, 96, 159, 223, 255, 255]));
    let picture = data.draw(&nearest(view), camera, [8, 1], 0);
    assert_eq!(row(&picture, 0), some(&[0, 0, 0, 0, 255, 255, 255, 255]));
}

/// The middle of the pixel is ¼ of a sample beside the first centre. The pixel covers that
/// sample and half of the next one.
#[test]
fn a_pixel_at_the_rim_averages_what_it_covers() {
    let data = Data::new([4, 1, 1], |at| f64::from(at.x) * 90.0).with_spacing([1.0, 1e3, 1.0]);
    let picture = data.draw(&view(&data.info, PLAIN), above(-0.25, 0.0, 2.5), [1, 1], 0);
    assert_eq!(grey(&picture, 0, 0), Some(30));

    // At a corner it covers 2 × 2 samples with a third of its area. What lies outside of the data
    // is no missing sample.
    let data = Data::new([4, 4, 1], |at| f64::from(at.x * 40 + at.y * 80));
    let picture = data.draw(&view(&data.info, PLAIN), above(-0.25, -0.25, 3.5), [1, 1], 0);
    assert_eq!(grey(&picture, 0, 0), Some(60));
}

/// The axes are treated on their own: here a pixel is 2 samples wide and ½ sample high.
#[test]
fn a_pixel_can_average_across_and_enlarge_down() {
    let codes = [[10.0, 30.0], [50.0, 90.0]];
    let data = Data::new([2, 2, 1], |at| codes[at.y as usize][at.x as usize])
        .with_spacing([1.0, 4.0, 1.0]);
    let plain = view(&data.info, PLAIN);
    let camera = above(0.5, 0.5, 2.0);
    let column = |view: &View| {
        let picture = data.draw(view, camera, [1, 4], 0);
        [0, 1, 2, 3].map(|y| grey(&picture, 0, y).unwrap())
    };
    assert_eq!(column(&nearest(plain.clone())), [20, 20, 70, 70]);
    // Rows at -¼, ¼, ¾ and 1¼.
    assert_eq!(column(&plain), [20, 33, 58, 70]);
}

/// A pixel covers 1½ × 1½ samples: one whole, two halves and a quarter.
#[test]
fn weights_of_both_axes_are_multiplied() {
    let mut codes = [[f64::NAN, 40.0], [80.0, 120.0]];
    let draw = |codes: [[f64; 2]; 2]| {
        let data = Data::new([2, 2, 1], |at| codes[at.y as usize][at.x as usize]);
        grey(&data.draw(&view(&data.info, PLAIN), above(0.25, 0.25, 1.5), [1, 1], 0), 0, 0)
    };
    // 1¼ of 2¼ have a value: (40 / 2 + 80 / 2 + 120 / 4) / 1¼.
    assert_eq!(draw(codes), Some(72));
    // Only ¾ of 2¼.
    codes[0][1] = f64::NAN;
    assert_eq!(draw(codes), None);
}

/// Contract C41, fixture B: level 1 is every second one of 13 samples, so its sample 2 is
/// sample 4 of level 0.
#[test]
fn a_level_of_every_second_sample_is_not_moved() {
    let data = Data::new([13, 1, 1], |at| f64::from(at.x) * 20.0).with_level(
        [7, 1, 1],
        [2.0, 1.0, 1.0],
        [0.0; 3],
    );
    let plain = view(&data.info, PLAIN);
    // One pixel per sample of level 0. Odd positions are on an edge of level 1.
    let camera = above(6.0, 0.0, 1.0);
    let boxes = [0, 20, 20, 40, 40, 60, 60, 80, 80, 100, 100, 120, 120];
    assert_eq!(row(&data.draw(&nearest(plain.clone()), camera, [13, 1], 1), 0), some(&boxes));
    let ramp = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    assert_eq!(row(&data.draw(&plain, camera, [13, 1], 1), 0), some(&ramp));
}

/// A pixel is exactly one sample of the level, but lies a quarter or a third of a sample beside
/// it. Whatever the spacing, rounding must not turn "exactly one" into "a little more".
#[test]
fn at_the_size_of_a_level_nearest_samples_are_not_mixed() {
    for (factor, ramp) in [(2, [10, 50, 90, 120]), (3, [13, 53, 93, 120])] {
        let size = 4 * factor;
        let width = f64::from(factor);
        for spacing in [1.0, 0.1, 0.3, 0.7, 1.1, 0.65] {
            let data = Data::new([size, 1, 1], |at| f64::from(at.x) * 40.0)
                .with_level([4, 1, 1], [width, 1.0, 1.0], [0.0; 3])
                .with_spacing([spacing, 1e3, 1.0]);
            let plain = view(&data.info, PLAIN);
            let camera = above(2.0 * width - 0.5, 0.0, width * spacing);
            let sharp = data.draw(&nearest(plain.clone()), camera, [4, 1], 1);
            assert_eq!(row(&sharp, 0), some(&[0, 40, 80, 120]), "{factor} · {spacing}");
            // The last one has no neighbour to be mixed with.
            let mixed = data.draw(&plain, camera, [4, 1], 1);
            assert_eq!(row(&mixed, 0), some(&ramp), "{factor} · {spacing}");
        }
    }
}

/// The samples of the coarse level end at 6½, those of the data at 9½.
#[test]
fn beyond_the_last_sample_of_a_level_it_is_repeated() {
    let data = Data::new([10, 1, 1], |at| f64::from(at.x + 1) * 50.0).with_level(
        [3, 1, 1],
        [2.0, 1.0, 1.0],
        [1.5, 0.0, 0.0],
    );
    let plain = view(&data.info, PLAIN);
    let camera = above(4.5, 0.0, 1.0);
    // Level coordinates from -¾ in steps of ½.
    let ramp = [50, 50, 63, 88, 113, 138, 150, 150, 150, 150];
    assert_eq!(row(&data.draw(&plain, camera, [10, 1], 1), 0), some(&ramp));
    let boxes = [50, 50, 50, 100, 100, 150, 150, 150, 150, 150];
    assert_eq!(row(&data.draw(&nearest(plain), camera, [10, 1], 1), 0), some(&boxes));
}

// Step 4.

#[test]
fn slices_without_a_value_are_left_out_of_a_slab() {
    let codes = [f64::NAN, 30.0, f64::NAN, 90.0, f64::NAN];
    let data = Data::new([1, 1, 5], |at| codes[at.z as usize]);
    let mut view = view(&data.info, PLAIN);
    let mut project = |focus, slices, projection| {
        view.focus.z = focus;
        view.slab = Slab::of(slices, projection);
        grey(&data.draw(&view, above(0.0, 0.0, 1.0), [1, 1], 0), 0, 0)
    };
    assert_eq!(project(2.0, 5, Projection::Mean), Some(60), "though most are missing");
    assert_eq!(project(2.0, 5, Projection::Maximum), Some(90));
    assert_eq!(project(2.0, 5, Projection::Minimum), Some(30));
    assert_eq!(project(4.0, 1, Projection::Mean), None);
}

/// First the average in the plane, then the largest of the averages. The largest sample is
/// 200, but no pixel of any slice is that bright.
#[test]
fn a_projection_compares_what_the_slices_show() {
    let codes = [[0.0, 200.0], [120.0, 100.0]];
    let data = Data::new([2, 2, 2], |at| codes[at.z as usize][at.x as usize]);
    let mut view = view(&data.info, PLAIN);
    view.slab = Slab::of(2, Projection::Maximum);
    view.focus.z = 0.0;
    let picture = data.draw(&view, above(0.5, 0.5, 2.0), [1, 1], 0);
    assert_eq!(grey(&picture, 0, 0), Some(110));
}

// Where things are.

/// Contract C49: neurological and radiological pictures, and one as it is stored.
#[test]
fn conventions_mirror_whole_pixels() {
    let mut data = Data::new([3, 2, 1], |at| f64::from(1 + at.x + 3 * at.y) * 10.0);
    data.info.space =
        Space { index_to_world: DAffine3::IDENTITY, unit: None, frame: SpaceFrame::Patient };
    let mut view = view(&data.info, PLAIN);
    let mut rows = |convention| {
        view.convention = convention;
        let picture = data.draw(&view, above(1.0, 0.5, 1.0), [3, 2], 0);
        [row(&picture, 0), row(&picture, 1)]
            .map(|row| row.into_iter().flatten().collect::<Vec<_>>())
    };
    assert_eq!(rows(Convention::AsStored), [[10, 20, 30], [40, 50, 60]]);
    // x runs to the patient's right and y to the front, which belongs at the top.
    assert_eq!(rows(Convention::Neurological), [[40, 50, 60], [10, 20, 30]]);
    assert_eq!(rows(Convention::Radiological), [[60, 50, 40], [30, 20, 10]]);
}

/// Contract C46: rows 2 apart and columns ½ apart. A turned space has the same distances.
#[test]
fn slices_have_the_shape_of_the_specimen() {
    let mut data = Data::new([4, 2, 1], |at| f64::from(1 + at.x + 4 * at.y) * 20.0);
    let turned = DMat3::from_rotation_z(0.4) * DMat3::from_diagonal(DVec3::new(0.5, 2.0, 1.0));
    for matrix in [DMat3::from_diagonal(DVec3::new(0.5, 2.0, 1.0)), turned] {
        data.info.space.index_to_world = DAffine3::from_mat3_translation(matrix, DVec3::splat(1e6));
        let view = nearest(view(&data.info, PLAIN));
        let picture = data.draw(&view, above(1.5, 0.5, 0.5), [4, 8], 0);
        for y in 0..8 {
            let expected = if y < 4 { [20, 40, 60, 80] } else { [100, 120, 140, 160] };
            assert_eq!(row(&picture, y), some(&expected), "row {y}");
        }
    }
}

/// 4.95 by 2.25 device pixels, and 3.5 by 0.75.
#[test]
fn a_picture_has_whole_device_pixels() {
    let data = Data::new([1, 1, 1], |_| 0.0);
    let view = view(&data.info, PLAIN);
    for (logical, pixel_ratio, pixels) in [([3.3, 1.5], 1.5, [5, 2]), ([2.8, 0.6], 1.25, [4, 1])] {
        let picture = Shot {
            info: &data.info,
            samples: &data,
            view: &view,
            camera: &above(0.0, 0.0, 1.0),
            extent: Extent { logical: DVec2::from(logical), pixel_ratio },
            level: 0,
            background: BACKGROUND,
            pending: PENDING,
        }
        .render();
        assert_eq!(picture.size(), UVec2::from(pixels));
    }
}

#[test]
fn each_time_has_its_own_picture() {
    let mut data = Data::new([1, 1, 1], |at| f64::from(at.time + 1) * 70.0);
    data.info.times = 3;
    let mut view = view(&data.info, PLAIN);
    // There is no fourth one. The last one is shown.
    let shown = [0, 1, 2, 3].map(|time| {
        view.time = time;
        grey(&data.draw(&view, above(0.0, 0.0, 1.0), [1, 1], 0), 0, 0).unwrap()
    });
    assert_eq!(shown, [70, 140, 210, 210]);
}

#[test]
fn the_chosen_level_is_drawn_and_one_that_does_not_exist_is_empty() {
    let data = Data::new([2, 2, 1], |at| f64::from(at.level + 1) * 70.0).with_averages([2, 2, 1]);
    let view = view(&data.info, PLAIN);
    let shown =
        [0, 1, 2].map(|level| row(&data.draw(&view, above(0.5, 0.5, 1.0), [2, 2], level), 0));
    assert_eq!(shown, [[Some(70); 2], [Some(140); 2], [None; 2]]);
}

// What the window cuts off.

const BELOW: [u8; 3] = MARKS[0].0;
const ABOVE: [u8; 3] = MARKS[1].0;

fn marked(mut view: View) -> View {
    view.channels.iter_mut().for_each(|channel| channel.marks = true);
    view
}

/// The colours of the first row.
fn colors<const N: usize>(picture: &Picture) -> [[u8; 3]; N] {
    let mut colors = [[0; 3]; N];
    for (x, out) in (0..).zip(&mut colors) {
        *out = color(picture, x, 0);
    }
    colors
}

/// Contract C66. The ends of a window are in it. Nothing is cut off where a sample is as bright as
/// the window reaches.
#[test]
fn what_the_window_cuts_off_is_marked() {
    let codes = [39.0, 40.0, 50.0, 60.0, 61.0, f64::NAN];
    let data = Data::new([6, 1, 1], |at| codes[at.x as usize]);
    let mut view = marked(nearest(view(&data.info, Window::new(40.0, 60.0))));
    let mut shown = |low: f64, high: f64, invert: bool| {
        view.channels[0].window = Some(Window { low, high });
        view.channels[0].invert = invert;
        colors::<6>(&data.draw(&view, above(2.5, 0.0, 1.0), [6, 1], 0))
    };
    let [black, middle, white] = [[0; 3], [128; 3], [255; 3]];
    assert_eq!(shown(40.0, 60.0, false), [BELOW, black, middle, white, ABOVE, PENDING.0]);
    // The value counts, not how bright it is.
    let turned = [BELOW, white, middle, black, ABOVE, PENDING.0];
    assert_eq!(shown(40.0, 60.0, true), turned);
    assert_eq!(shown(60.0, 40.0, false), turned);
    // A threshold divides the values, and cuts none of them off.
    assert_eq!(shown(50.0, 50.0, false), [black, black, black, white, white, PENDING.0]);
}

/// Contract C66. Averages, and what lies between two samples, count as they are drawn.
#[test]
fn marks_stand_for_the_value_that_is_shown() {
    let data = Data::new([2, 2, 1], |at| f64::from(at.x) * 100.0);
    let view = marked(view(&data.info, Window::new(20.0, 80.0)));
    // Codes 0, 0, 12.5, 37.5, 62.5, 87.5, 100 and 100.
    let shown: [_; 8] = colors(&data.draw(&view, above(0.5, 0.0, 0.25), [8, 1], 0));
    assert_eq!(shown, [BELOW, BELOW, BELOW, [74; 3], [181; 3], ABOVE, ABOVE, ABOVE]);
    // All samples under one pixel.
    let shown: [_; 1] = colors(&data.draw(&view, above(0.5, 0.5, 2.0), [1, 1], 0));
    assert_eq!(shown, [[128; 3]]);
}

/// Contract C66.
#[test]
fn only_the_channels_that_ask_for_it_are_marked() {
    let codes = [[0.0, 0.0, 200.0, 50.0], [200.0, 50.0, 0.0, 200.0]];
    let data = Data::new([4, 1, 1], |at| codes[at.channel as usize][at.x as usize]);
    let data = data.with_channels(2);
    let mut view = marked(nearest(view(&data.info, Window::new(40.0, 60.0))));
    let shown = |view: &View| colors::<4>(&data.draw(view, above(1.5, 0.0, 1.0), [4, 1], 0));
    // What is too bright in one of them counts before what is too dark in another.
    assert_eq!(shown(&view), [ABOVE, BELOW, ABOVE, ABOVE]);
    view.channels[1].marks = false;
    let [asked @ .., last] = shown(&view);
    assert_eq!(asked, [BELOW, BELOW, ABOVE]);
    assert!(![BELOW, ABOVE].contains(&last), "only the second channel is too bright there");
}

/// Contract C66. A number is a name there, and not too large or too small.
#[test]
fn labels_have_no_marks() {
    let labels = Data::new([3, 1, 1], |at| f64::from(at.x)).labels();
    let view = view(&labels.info, Window::new(1.0, 1.0));
    let draw = |view: &View| colors::<3>(&labels.draw(view, above(1.0, 0.0, 1.0), [3, 1], 0));
    assert_eq!(draw(&marked(view.clone())), draw(&view));
}
