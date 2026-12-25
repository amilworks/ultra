//! The GPU's pictures against those of the reference, and against each other.
//!
//! Random scenes find what nobody has thought of. The tests take the same ones every time.
//! To look at others, optimised because the reference is slow:
//!
//! ```sh
//! SEED=5000 SCENES=500 CARGO_PROFILE_TEST_OPT_LEVEL=3 \
//!     cargo test -p lens-gpu --test pictures random -- --nocapture
//! ```
#![expect(clippy::unwrap_used, reason = "tests")]

mod rig;

use lens_core::{
    Axis, BrickKey, Convention, Semantics, VoxelType, Window,
    camera::{PlaneCamera, Viewpoint, VolumeCamera},
    color::{ColorMap, Rgb},
    glam::{DQuat, DVec3, UVec2, UVec3, uvec3},
    picture::Picture,
    view::{
        Camera, ChannelColor, ChannelView, Detail, Interpolation, Look as Sight, Mixing,
        Projection, Slab, View, VolumeMode,
    },
};
use lens_plan::{
    State,
    frame::{PageEntry, Pass, PassKind, Rect},
    pacing::{Quality, Stroke},
};
use lens_testkit::{BACKGROUND, Coarser, Dice, Phantom, Recipe, cases, difference, save};
use rig::{
    Look, Rig, Shown,
    judge::{Expected, limit},
    random::Scene,
};

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|text| text.parse().ok()).unwrap_or(default)
}

impl Scene {
    fn look(&self) -> Look<'_> {
        Look {
            phantom: &self.phantom,
            view: &self.view,
            stage: &self.stage,
            cameras: std::slice::from_ref(&self.camera),
            quality: Quality::EXACT,
            fails: &|_| false,
            waits: &|_| false,
        }
    }

    fn is_volume(&self) -> bool {
        self.stage.viewports[0].look.normal().is_none()
    }

    fn is_label_picture(&self) -> bool {
        self.phantom.info.semantics == Semantics::Labels
    }

    /// Whether the picture is the one that the reference makes of the level that is shown.
    fn judge(&self, name: &str, shown: &Shown) -> Result<(), String> {
        let report = &shown.report.viewports[0];
        let expected = Expected {
            phantom: &self.phantom,
            view: &self.view,
            camera: report.camera,
            extent: self.extent(),
            level: report.detail.level,
            limit: limit(&self.phantom.info, &self.view, &report.camera),
        };
        assert_eq!(report.state, State::Complete, "{name}: {self}");
        expected
            .judge(name, &shown.picture)
            .map_err(|problem| format!("{name}: {problem}\n    {self}"))
    }
}

/// Draws scenes until `count` of them are of the kind that is asked for.
fn scenes(
    first: u64,
    count: usize,
    fits: impl Fn(&Scene) -> bool,
) -> impl Iterator<Item = (u64, Scene)> {
    (first..).map(|seed| (seed, Scene::new(seed))).filter(move |(_, scene)| fits(scene)).take(count)
}

/// One of four parts, so that they can run at the same time.
fn random_scenes(part: u64) {
    let (first, count) = (number("SEED", 0), number("SCENES", 160));
    let mut rig = Rig::new();
    let mut wrong = Vec::new();
    for seed in (first..first + count).skip(usize::try_from(part).unwrap()).step_by(4) {
        let scene = Scene::new(seed);
        let shown = rig.show(&scene.look());
        wrong.extend(scene.judge(&format!("random-{seed}"), &shown).err());
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

#[test]
fn random_scenes_match_the_reference_1() {
    random_scenes(0);
}

#[test]
fn random_scenes_match_the_reference_2() {
    random_scenes(1);
}

#[test]
fn random_scenes_match_the_reference_3() {
    random_scenes(2);
}

#[test]
fn random_scenes_match_the_reference_4() {
    random_scenes(3);
}

#[test]
fn every_case_matches_the_reference() {
    let mut rig = Rig::new();
    let mut wrong = Vec::new();
    for case in cases() {
        let stage = case.stage();
        let camera = case.camera.unwrap();
        let shown = rig.show(&Look {
            phantom: &case.phantom,
            view: &case.view,
            stage: &stage,
            cameras: &[camera],
            quality: Quality::EXACT,
            fails: &|_| false,
            waits: &|_| false,
        });
        let report = &shown.report.viewports[0];
        assert_eq!(report.detail.level, case.level(), "{}", case.name);
        let expected = Expected {
            phantom: &case.phantom,
            view: &case.view,
            camera: report.camera,
            extent: stage.viewports[0].extent(stage.pixel_ratio),
            level: report.detail.level,
            limit: case.tolerance.limit,
        };
        if let Err(problem) = expected.judge(case.name, &shown.picture) {
            wrong.push(format!("{}: {problem}", case.name));
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// Pages and cells in which nothing can be seen are left out. Here every page and every cell
/// claims to hold the brightest and the darkest samples there are, so nothing is.
#[test]
fn leaving_out_what_shows_nothing_changes_nothing() {
    let (mut quick, mut slow) = (Rig::new(), Rig::new());
    slow.skips = false;
    for (seed, scene) in scenes(20_000, 40, Scene::is_volume) {
        let quick = quick.show(&scene.look()).picture;
        let slow = slow.show(&scene.look()).picture;
        assert_eq!(difference(&slow, &quick, 0).outliers, 0, "{seed}: {scene}");
    }
}

/// Draws a pass piece by piece, as slow machines do: three tiles of this size at a time.
fn in_pieces(rig: &mut Rig, pass: &Pass, tile: UVec2) {
    let (size, quality) = (pass.rect.size, Quality::EXACT);
    let corners = (0..size.y)
        .step_by(tile.y as usize)
        .flat_map(|y| (0..size.x).step_by(tile.x as usize).map(move |x| UVec2::new(x, y)));
    let tiles: Vec<_> = corners.map(|min| Rect { min, size: tile.min(size - min) }).collect();
    let pieces = tiles.chunks(3);
    let last = pieces.len() - 1;
    for (number, piece) in pieces.enumerate() {
        let (first, last) = (number == 0, number == last);
        let stroke = Stroke::Piece { quality, rects: piece.to_vec(), first, last };
        rig.renderer.draw(&stroke, &quality.apply(pass));
    }
}

#[test]
fn pieces_make_the_same_picture_as_one_stroke() {
    let mut rig = Rig::new();
    for (seed, scene) in scenes(30_000, 30, |_| true) {
        let whole = rig.show(&scene.look()).picture;
        // Whole rows, or parts of them.
        for tile in [UVec2::new(1000, 7), UVec2::new(23, 32)] {
            rig.renderer.clear();
            let (frame, _) = rig.plan(&scene.look());
            in_pieces(&mut rig, &frame.passes[0], tile);
            let pieces = rig.capture(&frame);
            assert_eq!(difference(&whole, &pieces, 0).outliers, 0, "{seed}, {tile}: {scene}");
        }
    }
}

/// A narrow view through a very large volume needs a table with several layers.
#[test]
fn it_does_not_matter_where_in_the_table_a_brick_is_listed() {
    let mut rig = Rig::new();
    for (seed, scene) in scenes(70_000, 20, |_| true) {
        let expected = rig.show(&scene.look()).picture;
        rig.renderer.clear();
        let (frame, _) = rig.plan(&scene.look());
        for before in [100, 65_000, 200_000, 131_000, 0] {
            let mut frame = frame.clone();
            let pass = &mut frame.passes[0];
            pass.pages.splice(0..0, vec![PageEntry::UNMAPPED; before]);
            for window in &mut pass.windows {
                window.first += u32::try_from(before).unwrap();
            }
            rig.draw(&frame.passes[0], Quality::EXACT);
            let found = difference(&expected, &rig.capture(&frame), 0);
            assert_eq!(found.outliers, 0, "{seed}, {before}: {scene}");
        }
    }
}

/// Only rows that differ from the last table are copied.
#[test]
fn a_table_that_comes_back_is_written_again() {
    let mut rig = Rig::new();
    for (seed, scene) in scenes(70_000, 10, |_| true) {
        let expected = rig.show(&scene.look()).picture;
        rig.renderer.clear();
        let (mut frame, _) = rig.plan(&scene.look());
        // More than one row, because the last one is shorter and always copied.
        let length = frame.passes[0].pages.len() + 256;
        frame.passes[0].pages.resize(length, PageEntry::UNMAPPED);
        let mut empty = frame.clone();
        empty.passes[0].pages.fill(PageEntry::UNMAPPED);
        for frame in [&frame, &empty, &frame] {
            rig.draw(&frame.passes[0], Quality::EXACT);
        }
        let found = difference(&expected, &rig.capture(&frame), 0);
        assert_eq!(found.outliers, 0, "{seed}: {scene}");
    }
}

/// Samples in blocks that a coarser level keeps as they are.
fn blocks(seed: u64, size: UVec3, voxel: VoxelType, semantics: Semantics) -> Phantom {
    let recipe = Recipe {
        size,
        voxel,
        semantics,
        factors: vec![uvec3(2, 2, 2), uvec3(4, 4, 4)],
        coarser: Coarser::Reduce,
        chunk: UVec3::splat(32),
        ..Recipe::default()
    };
    Phantom::new(&recipe, |at| {
        let block = at.index / 4;
        let place = u64::from(block.x) << 40 | u64::from(block.y) << 20 | u64::from(block.z);
        let mut dice = Dice(seed ^ place.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        if dice.chance(0.6) { 0.0 } else { (dice.unit() * 200.0).floor() }
    })
}

/// Where a brick has not arrived, a coarser one takes its place. If that one says the same,
/// the picture is the same, however the holes lie.
#[test]
fn coarser_bricks_take_the_place_of_missing_ones() {
    let mut rig = Rig::new();
    let looks = [Sight::Z, Sight::X, Sight::Volume, Sight::Volume, Sight::Volume];
    let modes = [VolumeMode::Maximum, VolumeMode::Composite, VolumeMode::Surface, VolumeMode::Mean];
    for (seed, look) in (0_u64..).zip(looks.into_iter().cycle()).take(30) {
        let labels = seed % 3 == 2;
        let semantics = if labels { Semantics::Labels } else { Semantics::Intensity };
        let phantom = blocks(seed, uvec3(136, 128, 72), VoxelType::U16, semantics);
        let mut scene = Scene::of(phantom, look, &mut Dice(seed));
        scene.view.interpolation = Interpolation::Nearest;
        scene.view.volume.interpolation = Interpolation::Nearest;
        scene.view.volume.mode = modes[usize::try_from(seed / 5).unwrap() % modes.len()];
        let complete = rig.show(&scene.look());
        let level = complete.report.viewports[0].detail.level;
        if level == 2 {
            continue;
        }
        let holes = |key: &BrickKey| {
            let [x, y, z] = key.coord;
            key.level == level && Dice(seed ^ u64::from(x * 64 + y * 8 + z)).chance(0.5)
        };
        let with_holes = rig.show(&Look { fails: &holes, ..scene.look() });
        let state = with_holes.report.viewports[0].state;
        let found = difference(&complete.picture, &with_holes.picture, 1);
        let share = found.outliers as f64 / complete.picture.pixels().len() as f64;
        assert!(share < 0.002, "{seed}, {state:?}: {found:?}\n    {scene}");
    }
}

/// A channel of which nothing can be loaded would otherwise hide the others. The colours of a
/// picture cannot be switched off.
#[test]
fn a_lost_channel_is_as_if_it_were_switched_off() {
    let mut rig = Rig::new();
    let mut lost = 0;
    let has_others = |scene: &Scene| {
        scene.view.channels.len() > 1 && scene.phantom.info.semantics == Semantics::Intensity
    };
    for (seed, mut scene) in scenes(60_000, 40, has_others) {
        let channel = scene.view.channels[0].channel;
        let fails = |key: &BrickKey| key.channel == channel;
        let with_loss = rig.show(&Look { fails: &fails, ..scene.look() });
        lost += usize::from(with_loss.report.viewports[0].state == State::Incomplete);
        scene.view.channels.remove(0);
        let without = rig.show(&scene.look()).picture;
        assert_eq!(difference(&without, &with_loss.picture, 0).outliers, 0, "{seed}: {scene}");
    }
    assert!(lost > 30, "only {lost} of them have lost something");
}

const MODES: [VolumeMode; 4] =
    [VolumeMode::Maximum, VolumeMode::Mean, VolumeMode::Composite, VolumeMode::Surface];

/// Contract C17. A channel without values is not a dark one. Darkness hides the background, and in
/// many colours it is not even black.
#[test]
fn a_channel_of_which_nothing_has_arrived_is_as_if_it_were_switched_off() {
    let size = uvec3(60, 40, 16);
    let recipe = Recipe { size, channels: 2, factors: vec![UVec3::splat(2)], ..Recipe::default() };
    let mut scene = Scene::of(Phantom::shapes(&recipe), Sight::Volume, &mut Dice(1));
    scene.view = lens_testkit::view(&scene.phantom.info, Window::new(0.0, 250.0));
    scene.view.volume.detail = Detail::Full;
    scene.view.channels[0].invert = true;
    scene.view.channels[1].color = ChannelColor::Map(ColorMap::Viridis);
    let space = &scene.phantom.info.space;
    let camera = VolumeCamera::fit(space, size, scene.extent(), Viewpoint::Tilted, 1.0);
    let preview = Quality { resolution: 1.0, stride: 1.0, is_preview: true };
    let Rgb([r, g, b]) = BACKGROUND;
    let mut rig = Rig::new();
    // From farther away, a pixel has several rays.
    for (mode, scale) in MODES.into_iter().flat_map(|mode| [(mode, 1.0), (mode, 3.0)]) {
        scene.view.volume.mode = mode;
        scene.camera = Camera::Volume(VolumeCamera { scale: camera.scale * scale, ..camera });
        for quality in [Quality::EXACT, preview] {
            let look = Look { quality, ..scene.look() };
            let picture = rig.show(&Look { waits: &|_| true, ..look }).picture;
            let wrong = picture.pixels().iter().filter(|color| **color != [r, g, b, 255]).count();
            assert_eq!(wrong, 0, "{mode:?}, {scale}, {quality:?}: nothing is there");
            for late in 0..2 {
                let waits = |key: &BrickKey| key.channel == late;
                let late_one = rig.show(&Look { waits: &waits, ..look }).picture;
                let mut view = scene.view.clone();
                view.channels.retain(|channel| channel.channel != late);
                let other = rig.show(&Look { view: &view, ..look }).picture;
                let found = difference(&other, &late_one, 0);
                assert_eq!(found.outliers, 0, "{mode:?}, {scale}, {quality:?}, {late}: {found:?}");
            }
        }
    }
}

/// Beside a coarser brick that stands in, the next one may not be there. Between the two, an
/// average has a value as long as about half of it is known. Here a pixel is a tenth of a sample.
#[test]
fn a_coarser_brick_ends_half_a_sample_behind_its_last_one() {
    let size = uvec3(256, 40, 16);
    let voxel = VoxelType::U16;
    let recipe = Recipe { size, voxel, factors: vec![UVec3::splat(2)], ..Recipe::default() };
    let whole = Phantom::new(&recipe, |at| f64::from(100 * at.index.x));
    let first_half = Phantom::new(&recipe, |at| match at.index.x {
        x if x < 128 => f64::from(100 * x),
        _ => f64::NAN,
    });
    let mut scene = Scene::of(whole, Sight::Volume, &mut Dice(1));
    scene.view = lens_testkit::view(&scene.phantom.info, Window::new(12_000.0, 13_600.0));
    scene.view.volume.lighting = 0.0;
    let space = &scene.phantom.info.space;
    let camera = VolumeCamera::fit(space, size, scene.extent(), Viewpoint::Front, 1.0);
    scene.camera = Camera::Volume(VolumeCamera { scale: 0.1, ..camera });
    let mut rig = Rig::new();
    let waits = |key: &BrickKey| key.level == 0 || key.coord[0] > 0;
    for mode in MODES {
        scene.view.volume.mode = mode;
        let shown = rig.show(&Look { waits: &waits, ..scene.look() });
        let expected = Expected {
            phantom: &first_half,
            view: &scene.view,
            camera: scene.camera,
            extent: scene.extent(),
            level: 1,
            limit: limit(&first_half.info, &scene.view, &scene.camera),
        };
        let judged = expected.judge(&format!("half-{mode:?}"), &shown.picture);
        assert_eq!(judged, Ok(()), "{mode:?}");
    }
}

/// Largest average difference of a preview, of 255.
fn allowed(quality: Quality) -> f64 {
    if quality.resolution < 1.0 { 13.0 } else { 7.0 }
}

#[test]
fn previews_look_like_the_exact_picture() {
    let mut rig = Rig::new();
    let mut wrong = Vec::new();
    let is_volume = |scene: &Scene| scene.is_volume() && !scene.is_label_picture();
    for (seed, scene) in scenes(50_000, 40, is_volume) {
        let exact = rig.show(&scene.look()).picture;
        for (resolution, stride) in [(1.0, 1.0), (1.0, 2.0), (0.5, 2.0)] {
            let quality = Quality { resolution, stride, is_preview: true };
            let preview = rig.show(&Look { quality, ..scene.look() }).picture;
            let found = difference(&exact, &preview, 8);
            if found.mean > allowed(quality) {
                let name = format!("preview-{seed}-{resolution}-{stride}");
                save(&format!("{name}-expected"), &exact);
                save(&format!("{name}-actual"), &preview);
                wrong.push(format!("{seed}, {quality:?}: {found:?}\n    {scene}"));
            }
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// Bricks have no border, so a preview has to blend two of them where they meet. Here a pixel is a
/// tenth of a sample, and the brightness changes much from one sample to the next.
#[test]
fn previews_have_no_seams_between_bricks() {
    let size = uvec3(128, 60, 60);
    let recipe = Recipe { size, voxel: VoxelType::U16, ..Recipe::default() };
    let phantom = Phantom::new(&recipe, |at| f64::from(100 * (at.index.x + at.index.z)));
    let mut rig = Rig::new();
    let mut scene = Scene::of(phantom, Sight::Volume, &mut Dice(5));
    let quality = Quality { resolution: 1.0, stride: 1.0, is_preview: true };
    for (mode, around) in [(VolumeMode::Mean, 0.0), (VolumeMode::Surface, 0.6)] {
        scene.view = lens_testkit::view(&scene.phantom.info, Window::new(8700.0, 9900.0));
        scene.view.volume.mode = mode;
        scene.view.volume.lighting = 1.0;
        let space = &scene.phantom.info.space;
        let camera = VolumeCamera::fit(space, size, scene.extent(), Viewpoint::Front, 1.0);
        let orientation = DQuat::from_rotation_y(around);
        scene.camera = Camera::Volume(VolumeCamera { orientation, scale: 0.1, ..camera });
        let exact = rig.show(&scene.look()).picture;
        let preview = rig.show(&Look { quality, ..scene.look() }).picture;
        let found = difference(&exact, &preview, 8);
        assert_eq!(found.outliers, 0, "{mode:?}: {found:?}");
    }
}

/// A GPU gives up on a pixel that takes too long, and draws nothing from then on. So every ray
/// is a pixel of its own, however many of them are averaged.
#[test]
fn a_pixel_with_many_rays_is_not_too_much_for_a_gpu() {
    let size = UVec3::splat(160);
    let recipe = Recipe { size, voxel: VoxelType::U16, channels: 2, ..Recipe::default() };
    let phantom = Phantom::new(&recipe, |at| f64::from((at.index.x ^ at.index.y ^ at.index.z) & 7));
    let mut rig = Rig::new();
    let mut scene = Scene::of(phantom, Sight::Volume, &mut Dice(7));
    scene.view = lens_testkit::view(&scene.phantom.info, Window::new(0.0, 8.0));
    scene.view.volume.mode = VolumeMode::Composite;
    scene.view.volume.density = 0.001;
    scene.view.volume.floor = 0.0;
    scene.view.volume.lighting = 1.0;
    let space = scene.phantom.info.space.clone();
    let fitted = VolumeCamera::fit(&space, size, scene.extent(), Viewpoint::Tilted, 1.0);
    let scale = 7.5 * space.finest_spacing() * scene.stage.pixel_ratio;
    scene.camera = Camera::Volume(VolumeCamera { scale, ..fitted });
    let (frame, _) = rig.plan(&scene.look());
    let PassKind::Volume(volume) = &frame.passes[0].kind else { panic!("this is a volume") };
    assert_eq!(volume.rays_per_pixel, 8);
    let first = rig.show(&scene.look()).picture;
    let second = rig.show(&scene.look()).picture;
    assert_eq!(first, second);
    let middle = first.get(first.size().x / 2, first.size().y / 2);
    assert_ne!(middle, first.get(0, 0), "the volume is in the middle of the picture");
}

/// Makes the slab of a slice thick, and looks at it from so far away that a pixel covers up to
/// `most` samples of every slice along each edge.
fn thicken(scene: &mut Scene, slices: [u64; 2], most: f64, dice: &mut Dice) {
    let slices = u32::try_from(dice.between(slices[0], slices[1])).unwrap();
    let projections = [Projection::Maximum, Projection::Minimum, Projection::Mean];
    scene.view.slab = Slab::of(slices, dice.pick(&projections));
    if let Camera::Plane(camera) = &mut scene.camera {
        let space = &scene.phantom.info.space;
        let sample = PlaneCamera::native_scale(camera.normal, space, scene.stage.pixel_ratio);
        camera.scale = sample * dice.within(most / 4.0, most);
    }
}

/// A pixel of a thick slab reads so many samples that it is divided: each part finds what some
/// of the slices hold.
#[test]
fn thick_slabs_from_far_away_match_the_reference() {
    let mut rig = Rig::new();
    let mut wrong = Vec::new();
    let is_large_slice = |scene: &Scene| {
        let size = scene.phantom.info.size();
        !scene.is_volume() && !scene.is_label_picture() && size.min_element() > 40
    };
    for (seed, mut scene) in scenes(70_000, 40, is_large_slice) {
        thicken(&mut scene, [40, 150], 24.0, &mut Dice(seed));
        let shown = rig.show(&scene.look());
        wrong.extend(scene.judge(&format!("thick-{seed}"), &shown).err());
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// A slab of one channel is drawn as a whole. Of eight channels that are all the same it is
/// divided, and looks the same, whichever bricks are not there.
#[test]
fn dividing_a_slab_changes_nothing() {
    let mut rig = Rig::new();
    let mut states = Vec::new();
    for seed in 0..40 {
        let dice = &mut Dice(seed);
        let recipe = Recipe {
            size: uvec3(150, 140, 60),
            voxel: dice.pick(&[VoxelType::U8, VoxelType::I16, VoxelType::F32]),
            channels: 8,
            factors: dice.pick(&[vec![], vec![uvec3(3, 3, 1), uvec3(8, 8, 3)]]),
            coarser: Coarser::Stride,
            no_data: dice.chance(0.5).then_some(7.0),
            chunk: uvec3(64, 64, dice.pick(&[1, 4])),
            ..Recipe::default()
        };
        let bubble = dice.roll();
        let phantom = Phantom::new(&recipe, |at| {
            let block = at.index / 16;
            let mut noise = Dice(bubble ^ u64::from(block.x * 256 + block.y * 16 + block.z));
            if noise.chance(0.2) { f64::NAN } else { 250.0 * noise.unit() + at.unit.x }
        });
        let look = dice.pick(&[Sight::Z, Sight::Y, Sight::X]);
        let mut scene = Scene::of(phantom, look, dice);
        thicken(&mut scene, [30, 60], 2.0, dice);
        scene.view.mixing = Mixing::Maximum;
        let first = scene.view.channels[0];
        for channel in &mut scene.view.channels {
            *channel = ChannelView { channel: channel.channel, ..first };
        }
        let share = dice.pick(&[0.0, 0.03, 0.2]);
        let fails = |key: &BrickKey| {
            let [x, y, z] = key.coord;
            Dice(seed ^ u64::from(key.level << 24 | x << 16 | y << 8 | z)).chance(share)
        };
        let preview = Quality { resolution: 1.0, stride: 2.0, is_preview: true };
        let quality = dice.pick(&[Quality::EXACT, Quality::EXACT, preview]);
        let divided = rig.show(&Look { quality, fails: &fails, ..scene.look() });
        scene.view.channels.truncate(1);
        let whole = rig.show(&Look { quality, fails: &fails, ..scene.look() });
        let found = difference(&whole.picture, &divided.picture, 1);
        assert_eq!(found.outliers, 0, "{seed}: {found:?}\n    {scene}");
        states.push(whole.report.viewports[0].state);
    }
    for state in [State::Complete, State::Incomplete] {
        assert!(states.contains(&state), "{states:?}");
    }
}

/// Every second slice is dark, the others are bright.
#[test]
fn a_preview_reads_only_every_second_slice_of_a_slab() {
    let recipe = Recipe { size: uvec3(60, 50, 40), ..Recipe::default() };
    let phantom = Phantom::new(&recipe, |at| match at.index.z {
        z if z.is_multiple_of(2) => f64::from(50 + z),
        _ => 200.0,
    });
    let mut scene = Scene::of(phantom, Sight::Z, &mut Dice(3));
    let info = &scene.phantom.info;
    let layout = info.space.layout(Axis::Z, Convention::AsStored);
    let camera = PlaneCamera::fit(layout, &info.space, info.size(), scene.extent(), 4.0);
    scene.camera = Camera::Plane(camera);
    let mut rig = Rig::new();
    let mut middle = |z, slices, quality| {
        let focus = DVec3::new(30.0, 25.0, z);
        let slab = Slab::of(slices, Projection::Maximum);
        let plain = lens_testkit::view(&scene.phantom.info, Window::new(0.0, 255.0));
        let view = View { focus, slab, ..plain };
        let picture = rig.show(&Look { quality, view: &view, ..scene.look() }).picture;
        picture.get(picture.size().x / 2, picture.size().y / 2).unwrap()[0]
    };
    let preview = Quality { resolution: 1.0, stride: 2.0, is_preview: true };
    // Slices 11 to 30.
    assert_eq!(middle(20.0, 20, Quality::EXACT), 200);
    assert_eq!(middle(20.0, 20, preview), 80);
    // A single slice is always shown.
    for (z, bright) in [(20.0, 70), (21.0, 200)] {
        assert_eq!(middle(z, 1, Quality::EXACT), bright);
        assert_eq!(middle(z, 1, preview), bright);
    }
}

/// Two pictures that share a renderer do not disturb each other.
#[test]
fn a_picture_does_not_depend_on_the_one_before() {
    let mut shared = Rig::new();
    let pictures: Vec<(u64, Picture)> = scenes(60_000, 12, |_| true)
        .map(|(seed, scene)| (seed, shared.show(&scene.look()).picture))
        .collect();
    for (seed, picture) in pictures {
        let mut fresh = Rig::new();
        assert_eq!(fresh.show(&Scene::new(seed).look()).picture, picture, "{seed}");
    }
}
