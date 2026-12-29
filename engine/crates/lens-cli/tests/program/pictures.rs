//! What is drawn, compared with the definition of the picture.

use std::{fs, thread};

use lens_core::{
    Space, VoxelType, Window,
    camera::{Extent, PlaneCamera, Viewpoint, VolumeCamera},
    color::Rgb,
    glam::{DVec3, UVec2, UVec3, uvec3},
    picture::Picture,
    view::{Camera, ChannelColor, ChannelView, Look, View, VolumeMode},
};
use lens_cpu::Shot;
use lens_testkit::{Case, Dice, Phantom, Recipe, Tolerance, assert_matches, cases};
use serde_json::json;

use crate::{Folder, render, set};

const SIZE: UVec2 = UVec2::new(96, 72);
const PIXELS: &str = "96x72";

/// The scene as the program sees it, with everything in sight.
fn whole(case: Case) -> Case {
    let info = &case.phantom.info;
    let extent = Extent { logical: SIZE.as_dvec2(), pixel_ratio: 1.0 };
    let camera = match case.look.normal() {
        Some(normal) => {
            let layout = info.space.layout(normal, case.view.convention);
            Camera::Plane(PlaneCamera::fit(layout, &info.space, info.size(), extent, 1.02))
        }
        None => {
            let tilted = Viewpoint::Tilted;
            Camera::Volume(VolumeCamera::fit(&info.space, info.size(), extent, tilted, 1.0))
        }
    };
    Case { camera: Some(camera), size: SIZE, pixel_ratio: 1.0, ..case }
}

/// The picture that `docs/picture.md` defines, straight from the samples.
fn expected(case: &Case) -> Picture {
    let shot = Shot {
        info: &case.phantom.info,
        samples: &case.phantom,
        view: &case.view,
        camera: case.camera.as_ref().unwrap(),
        extent: Extent { logical: SIZE.as_dvec2(), pixel_ratio: 1.0 },
        level: case.level(),
        background: Rgb::BLACK,
        pending: Rgb::BLACK,
    };
    shot.render()
}

/// Draws a scene with these options on the GPU and with the reference, and compares both.
fn check(case: &Case, store: &str, picture: &str, options: &[&str]) {
    let expected = expected(case);
    let look = json!(case.look);
    let options = [&["--look", look.as_str().unwrap(), "--size", PIXELS], options].concat();
    for (by, tolerance) in [("gpu", case.tolerance), ("reference", Tolerance::NONE)] {
        let reference = (by == "reference").then_some("--reference");
        let options = [&options, reference.as_slice()].concat();
        let (actual, stats) = render(store, picture, &options);
        assert_eq!(stats["level"], case.level(), "{} by {by}", case.name);
        assert_eq!(stats["gpu"].is_string(), by == "gpu", "{stats}");
        assert_matches(&format!("lens-{}-{by}", case.name), &expected, &actual, tolerance);
    }
}

fn check_scenes(names: &[&str]) {
    let mut found = 0;
    for case in cases().into_iter().filter(|case| names.contains(&case.name)) {
        let case = whole(case);
        let folder = Folder::new(case.name);
        case.phantom.save(folder.path("store").as_ref());
        let view = folder.write("view.json", json!(case.view).to_string());
        check(&case, &folder.path("store"), &folder.path("picture.png"), &["--view", &view]);
        found += 1;
    }
    assert_eq!(found, names.len(), "some of {names:?} are gone");
}

#[test]
fn slices_are_drawn_as_defined_on_the_gpu_and_without_one() {
    check_scenes(&[
        "slice-i16",
        "slice-f32-missing",
        "gamma-above-1-reversed",
        "eight-channels-added",
        "level-2-reduced",
        "cropped-level",
        "every-third-sample-nearest",
        "look-along-x",
        "slab-mean-of-8-at-the-end",
        "slab-minimum-of-every-second-slice",
        "labels-u32",
        "second-time-1.5-pixels",
    ]);
}

#[test]
fn volumes_are_drawn_as_defined_on_the_gpu_and_without_one() {
    check_scenes(&[
        "maximum-of-4-channels",
        "mean-with-holes",
        "composite-of-2-channels",
        "composite-at-another-time",
        "cut-in-level-2",
        "surface-cut-open",
        "label-volume-cut-open",
        "composite-in-perspective",
    ]);
}

fn scene(name: &'static str, phantom: &Phantom, look: Look, view: View) -> Case {
    whole(Case {
        name,
        phantom: phantom.clone(),
        view,
        look,
        camera: None,
        size: SIZE,
        pixel_ratio: 1.0,
        tolerance: if look == Look::Volume { Tolerance::PROJECTION } else { Tolerance::SLICE },
    })
}

fn channel(phantom: &Phantom, number: u32, (low, high): (f64, f64), color: [u8; 3]) -> ChannelView {
    ChannelView {
        window: Some(Window { low, high }),
        color: ChannelColor::Solid(Rgb(color)),
        ..ChannelView::first(&phantom.info, number)
    }
}

/// The second level ends with this slice. For the next ones, which the engine reads ahead, the
/// first level is all there is, and it lies in one block with what this slice needs.
#[test]
fn the_last_slice_of_a_level_is_drawn_from_the_finer_one() {
    let folder = Folder::new("last-slice");
    let recipe =
        Recipe { size: uvec3(64, 64, 32), factors: vec![uvec3(2, 2, 1)], ..Recipe::default() };
    let phantom = Phantom::shapes(&recipe);
    phantom.save(folder.path("store").as_ref());
    set(&folder, "store/1/zarr.json", "/shape", json!([1, 1, 20, 32, 32]));
    let view = View {
        focus: DVec3::new(32.0, 32.0, 19.0),
        channels: vec![channel(&phantom, 0, (0.0, 255.0), [255; 3])],
        ..View::first(&phantom.info)
    };
    let case = scene("last-slice", &phantom, Look::Z, view);
    let options = ["--at", "32,32,19", "--channel", "0:0:255:#ffffff"];
    check(&case, &folder.path("store"), &folder.path("picture.png"), &options);
}

/// The second level is fine enough for the size of a pixel. But its samples are averages, and those
/// say little about which samples are above a threshold.
#[test]
fn a_threshold_is_compared_with_the_samples_of_the_finest_level() {
    let folder = Folder::new("threshold");
    let recipe = Recipe {
        size: uvec3(240, 180, 1),
        voxel: VoxelType::U16,
        factors: vec![uvec3(2, 2, 1)],
        ..Recipe::default()
    };
    let noise =
        Phantom::new(&recipe, |at| 60_000.0 * Dice((at.index.x + 240 * at.index.y).into()).unit());
    noise.save(folder.path("store").as_ref());
    let (store, picture) = (folder.path("store"), folder.path("picture.png"));
    for (window, level) in [((30_000.5, 30_000.5), 0), ((20_000.0, 40_000.0), 1)] {
        let channels = vec![channel(&noise, 0, window, [255; 3])];
        let view = View { channels, ..View::first(&noise.info) };
        let case = scene("threshold", &noise, Look::Z, view);
        assert_eq!(case.level(), level);
        let shown = format!("0:{}:{}:#ffffff", window.0, window.1);
        check(&case, &store, &picture, &["--channel", &shown]);
    }
}

/// Three channels at two time points, with three levels.
fn series() -> Phantom {
    Phantom::shapes(&Recipe {
        size: uvec3(90, 70, 40),
        voxel: VoxelType::U16,
        channels: 3,
        times: 2,
        factors: vec![uvec3(2, 2, 1), uvec3(4, 4, 2)],
        ..Recipe::default()
    })
}

#[test]
fn the_options_choose_time_place_channels_windows_and_colours() {
    let folder = Folder::new("options");
    let phantom = series();
    phantom.save(folder.path("store").as_ref());
    let view = View {
        time: 1,
        focus: DVec3::new(11.0, 52.0, 7.0),
        channels: vec![
            channel(&phantom, 2, (30_000.0, 1000.0), [255, 128, 0]),
            channel(&phantom, 0, (500.0, 2e4), [0, 64, 255]),
        ],
        ..View::first(&phantom.info)
    };
    let options =
        "--time 1 --at 11,52,7 --channel 2:30000:1000:#ff8000 --channel 0:500:2e4:#0040ff";
    let options: Vec<_> = options.split(' ').collect();
    for look in [Look::X, Look::Y, Look::Z] {
        let case = scene("options", &phantom, look, view.clone());
        check(&case, &folder.path("store"), &folder.path("picture.png"), &options);
    }
}

#[test]
fn options_go_on_top_of_a_stored_view() {
    let folder = Folder::new("stored-view");
    let phantom = series();
    phantom.save(folder.path("store").as_ref());
    let window = (2000.0, 35_000.0);
    let mut view = View::first(&phantom.info);
    view.channels = vec![
        channel(&phantom, 0, (0.0, 1.0), [9; 3]),
        ChannelView { gamma: 0.5, ..channel(&phantom, 1, window, [255; 3]) },
    ];
    view.volume.mode = VolumeMode::Surface;
    let stored = folder.write("view.json", json!(view).to_string());

    view.time = 1;
    view.channels = vec![ChannelView { gamma: 0.5, ..channel(&phantom, 1, window, [0, 255, 255]) }];
    view.volume.mode = VolumeMode::Mean;
    let case = scene("stored-view", &phantom, Look::Volume, view);
    let options = ["--view", &stored, "--time", "1", "--channel", "1:#00ffff", "--mode", "mean"];
    check(&case, &folder.path("store"), &folder.path("picture.png"), &options);
}

#[test]
fn a_channel_without_a_window_gets_one_from_its_samples() {
    let folder = Folder::new("windows");
    // In the whole range of the type these would all be black.
    let recipe = Recipe { voxel: VoxelType::U16, channels: 2, ..Recipe::default() };
    let phantom = Phantom::new(&recipe, |at| 1000.0 + at.unit.x * 50.0 + f64::from(at.channel));
    phantom.save(folder.path("store").as_ref());
    for options in [&[][..], &["--reference"], &["--channel", "1"], &["--look", "volume"]] {
        let options = [&["--size", PIXELS], options].concat();
        let (picture, _) = render(&folder.path("store"), &folder.path("picture.png"), &options);
        let brightest = picture.pixels().iter().flat_map(|[r, g, b, _]| [r, g, b]).max();
        assert!(brightest > Some(&200), "{options:?}: {brightest:?}");
    }
}

/// Its colours share a window. Blue is nowhere in it, which says nothing about how bright the
/// others are.
#[test]
fn a_dark_series_in_colour_is_brightened_as_a_whole() {
    let folder = Folder::new("dark-colours");
    let recipe = Recipe { size: uvec3(96, 72, 1), channels: 3, times: 2, ..Recipe::default() };
    let phantom = Phantom::new(&recipe, |at| [40.0, 20.0, 0.0][at.channel as usize] * at.unit.x);
    phantom.save(folder.path("store").as_ref());
    for options in [&[][..], &["--reference"], &["--time", "1"]] {
        let options = [&["--size", PIXELS], options].concat();
        let (picture, _) = render(&folder.path("store"), &folder.path("picture.png"), &options);
        let brightest = |color: usize| picture.pixels().iter().map(|pixel| pixel[color]).max();
        let [red, green, blue] = [0, 1, 2].map(|color| brightest(color).unwrap());
        assert_eq!((red, blue), (255, 0), "{options:?}");
        assert!((120..136).contains(&green), "half as bright as red, {options:?}: {green}");
    }
}

/// How long a stroke takes, and which level arrives first, must not show. Both are different for
/// programs that run at the same time. They would show in noise, with several rays for a pixel.
#[test]
fn the_same_command_gives_the_same_bytes() {
    let folder = Folder::new("same-bytes");
    let recipe = Recipe {
        size: UVec3::splat(60),
        factors: vec![UVec3::splat(2)],
        space: Space::from_spacing(DVec3::new(1.0, 1.0, 0.2), None),
        ..Recipe::default()
    };
    let noise = Phantom::new(&recipe, |at| {
        let [x, y, z] = at.index.to_array();
        Dice((x + 60 * (y + 60 * z)).into()).unit() * 250.0
    });
    noise.save(folder.path("store").as_ref());
    for look in ["x", "volume"] {
        let options = ["--look", look, "--size", "200x150", "--channel", "0:180:260"];
        let draw = |name| {
            render(&folder.path("store"), &folder.path(name), &options);
            fs::read(folder.path(name)).unwrap()
        };
        let [first, second, third] = thread::scope(|scope| {
            let programs = ["1.png", "2.png", "3.png"].map(|name| scope.spawn(move || draw(name)));
            programs.map(|program| program.join().unwrap())
        });
        assert!(first == second && second == third, "{look}");
    }
}

/// The next slice is in another file.
#[test]
fn only_what_the_picture_needs_is_read_and_counted() {
    let folder = Folder::new("stats");
    let recipe = Recipe { size: uvec3(60, 50, 130), ..Recipe::default() };
    Phantom::shapes(&recipe).save(folder.path("store").as_ref());
    let needed = ["zarr.json", "0/zarr.json", "0/c/0/0/0/0/0"]
        .map(|file| fs::metadata(folder.path(&format!("store/{file}"))).unwrap().len());
    let expected = (json!(needed.len()), json!(needed.iter().sum::<u64>()));
    for reference in [None, Some("--reference")] {
        let options =
            [&["--at", "30,25,63", "--channel", "0:0:255"], reference.as_slice()].concat();
        let (_, stats) = render(&folder.path("store"), &folder.path("picture.png"), &options);
        assert_eq!((&stats["requests"], &stats["bytesRead"]), (&expected.0, &expected.1));
        let times = ["opened", "firstPicture", "exactPicture"].map(|name| stats[name].as_f64());
        assert!(times.is_sorted() && times[0] > Some(0.0), "{stats}");
    }
}
