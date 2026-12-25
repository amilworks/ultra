//! What is on screen while the channels arrive one after the other, looked at with every refresh.

use super::{
    lost::{drawn, has_hole, pages_of},
    *,
};

/// The first channel arrives after 400 ms, and each of the others 400 ms later.
fn one_by_one(job: &Job) -> f64 {
    400.0 * f64::from(job.request.key.channel + 1)
}

/// How many channels the first viewport shows, each time that changes. 0 if there are holes.
fn story(
    sim: &mut Simulation,
    answer_ms: impl Fn(&Job) -> f64,
    mut look: impl FnMut(&Simulation),
) -> Vec<usize> {
    let mut seen = Vec::new();
    sim.watch(2000.0, answer_ms, |sim| {
        seen.push(if has_hole(sim, 0) { 0 } else { drawn(sim)[0] });
        look(sim);
    });
    seen.dedup();
    seen
}

fn three_channels(looks: &[Look]) -> Simulation {
    let mut sim = Simulation::new(stack(3, 1), looks, limits(256));
    let every = [0, 1, 2].map(|channel| ChannelView {
        window: Some(Window::new(0.0, 100.0)),
        ..ChannelView::first(sim.planner.source().unwrap(), channel)
    });
    sim.set(|view| view.channels = every.to_vec());
    sim
}

/// None of them hides the others while it is on its way.
#[test]
fn each_channel_is_seen_as_soon_as_it_arrives() {
    let mut sim = three_channels(&[Look::Z]);
    assert_eq!(story(&mut sim, one_by_one, |_| ()), [0, 1, 2, 3]);
}

/// Somebody goes to another slice across z. The one across x and the volume have all they need.
#[test]
fn the_other_viewports_stay_as_they_are_while_one_waits() {
    let mut sim = three_channels(&[Look::Z, Look::X, Look::Volume]);
    sim.settle();
    sim.scrub(2);
    let seen = story(&mut sim, one_by_one, |sim| {
        assert_eq!((&drawn(sim)[1..], has_hole(sim, 1)), (&[3, 3][..], false));
        assert_eq!(sim.last.report.channels, [0, 1, 2]);
    });
    assert_eq!(seen, [3, 0, 1, 2, 3], "for a moment the slice before stays");
}

/// The volume is as empty at one slice as at the other, so there is nothing to wait for.
#[test]
fn a_slice_is_seen_while_the_volume_beside_it_is_loading() {
    let mut sim = Simulation::new(stack(2, 1), &[Look::Z, Look::X, Look::Volume], limits(256));
    let answer_ms = |job: &Job| if is_across_z(job) { 50.0 } else { 9000.0 };
    for z in 2..12 {
        sim.scrub(z);
        sim.watch(100.0, answer_ms, |_| ());
        let holes = [0, 1, 2].map(|viewport| has_hole(&sim, viewport));
        assert_eq!((sim.shown(), holes), (z, [false, true, true]));
    }
}

/// Two channels at nine time points, with four blocks for each slice across z and nothing coarser.
fn four_blocks(looks: &[Look]) -> Simulation {
    let mut info = stack(2, 9);
    info.levels.truncate(1);
    let loading = LoadLimits { jobs: 24, bytes: 64 << 20 };
    let mut sim = Simulation::new(info, looks, Limits { loading, ..limits(256) });
    sim.dense = true;
    sim
}

/// Whether a job brings this block of a slice across z. The last one is `[1, 1]`.
fn is_block(job: &Job, channel: u32, place: [u32; 2]) -> bool {
    let key = job.request.key;
    let [x, y, _] = key.coord;
    is_across_z(job) && (key.channel, [x, y]) == (channel, place)
}

fn is_across_z(job: &Job) -> bool {
    job.request.brick == BrickShape::planar(Axis::Z)
}

/// The first channel is there, and one block of the second.
fn five_of_eight() -> Simulation {
    let mut sim = four_blocks(&[Look::Z]);
    sim.send(|job| job.request.key.channel == 0);
    sim.send(|job| is_block(job, 1, [0, 0]));
    assert_eq!((drawn(&sim), has_hole(&sim, 0)), (vec![1], false));
    sim
}

/// Entries of the first pass for bricks that are there.
fn mapped(sim: &Simulation) -> usize {
    let pages = &sim.last.frame.passes[0].pages;
    pages.iter().filter(|entry| entry.page() != Page::Unmapped).count()
}

/// The second channel has arrived in part when somebody goes there. That it was seen before is no
/// reason to hide the first one.
#[test]
fn another_slice_and_another_time_point_begin_with_what_is_there() {
    let steps: [fn(&mut View); 2] = [|view| view.focus.z = 2.0, |view| view.time = 8];
    for step in steps {
        let mut sim = four_blocks(&[Look::Z]);
        sim.settle();
        sim.set(step);
        let answer_ms = |job: &Job| {
            let key = job.request.key;
            if key.channel == 0 { 30.0 } else { 100.0 + 400.0 * f64::from(key.coord[0]) }
        };
        assert_eq!(story(&mut sim, answer_ms, |_| ()), [2, 1, 2]);
    }
}

/// The blocks of a place arrive together. The first channel is there completely before the other
/// one is.
#[test]
fn a_place_that_is_complete_stays() {
    let mut sim = four_blocks(&[Look::Z]);
    sim.plan();
    let order: Vec<_> = sim.open.iter().take(8).map(|job| job.request.key.channel).collect();
    assert_eq!(order, [0, 1, 0, 1, 0, 1, 0, 1]);
    for _ in 0..8 {
        assert_eq!((drawn(&sim), has_hole(&sim, 0)), (vec![2], true));
        sim.arrive(0);
        sim.plan();
    }
    assert_eq!((drawn(&sim), has_hole(&sim, 0)), (vec![2], false));
}

/// There is no place where both can be seen.
#[test]
fn parts_in_different_places_keep_nothing_back() {
    let mut sim = four_blocks(&[Look::Z]);
    sim.send(|job| is_block(job, 1, [1, 1]));
    for place in [[0, 0], [1, 0], [0, 1]] {
        sim.send(|job| is_block(job, 0, place));
        assert_eq!(drawn(&sim), [2]);
    }
    sim.send(|job| is_block(job, 0, [1, 1]));
    assert_eq!((drawn(&sim), has_hole(&sim, 0)), (vec![1], false));
}

/// Nothing of the second channel can be loaded for the slice across z, and of the first one a
/// block is missing. The slice across x has both.
#[test]
fn a_lost_channel_does_not_hide_a_part_of_the_others() {
    for looks in [&[Look::Z][..], &[Look::Z, Look::X]] {
        let mut sim = four_blocks(looks);
        sim.send(|job| match job.request.key.channel {
            0 => !is_block(job, 0, [1, 1]),
            _ => !is_across_z(job),
        });
        sim.failure = Failure::Offline;
        sim.broken = Some(|_| true);
        sim.watch(4000.0, |_| 30.0, |_| ());
        assert_eq!((&drawn(&sim)[..], mapped(&sim)), (&[1, 2][..looks.len()], 3));
    }
}

/// Of the next time point there are three blocks of the first channel. The connection goes, and
/// nobody expects anything of the second one there any more.
#[test]
fn what_is_held_does_not_lose_a_channel() {
    let mut sim = four_blocks(&[Look::Z]);
    sim.set(|view| view.time = 8);
    sim.send(|job| {
        let is_first = job.request.key.channel == 0 && !is_block(job, 0, [1, 1]);
        is_first && job.request.key.time == 8
    });
    sim.set(|view| view.time = 0);
    sim.send(|job| job.request.key.time == 0);
    let before = sim.last.frame.passes.clone();
    assert_eq!((drawn(&sim), has_hole(&sim, 0)), (vec![2], false));
    sim.failure = Failure::Offline;
    sim.broken = Some(|_| true);
    sim.set(|view| view.time = 8);
    sim.watch(200.0, |_| 30.0, |sim| assert_eq!(sim.last.frame.passes, before));
    sim.watch(200.0, |_| 30.0, |_| ());
    assert_eq!((sim.last.report.shown.time, drawn(&sim), mapped(&sim)), (8, vec![1], 3));
}

/// Both show the same place in the same slice. In the first, which is narrow, one block is seen.
/// In the other one there are two, and of the second channel one of them is missing.
#[test]
fn every_viewport_goes_by_what_it_has_itself() {
    let mut sim = four_blocks(&[Look::Z, Look::Z]);
    let mut stage = sim.planner.stage().clone();
    stage.viewports[0].width = 100.0;
    sim.planner.set_stage(stage);
    sim.planner.gesture(1, Gesture::Zoom { factor: 12.0, x: 600.0, y: 150.0 });
    sim.planner.gesture(1, Gesture::Pan { dx: 130.0, dy: 200.0 });
    sim.send(|job| job.request.key.channel == 0);
    sim.send(|job| is_block(job, 1, [0, 0]));
    assert_eq!([0, 1].map(|i| sim.report(i).channels[1].wanted), [1, 2]);
    for _ in 0..2 {
        assert_eq!((drawn(&sim), has_hole(&sim, 1)), (vec![2, 1], false));
        sim.plan();
    }
}

/// Then nothing more will come, but what is there is as good as before.
#[test]
fn a_refusal_brings_no_channel_with_holes() {
    let mut sim = five_of_eight();
    sim.failure = Failure::SignedOut;
    sim.broken = Some(|_| true);
    sim.watch(500.0, |_| 30.0, |sim| assert!(!has_hole(sim, 0)));
    let problem = sim.last.report.problem;
    assert_eq!((drawn(&sim), problem), (vec![1], Some(Failure::SignedOut)));
}

/// Beside the picture nothing is missing. That is no reason to show a channel with holes later.
#[test]
fn a_look_beside_the_picture_changes_nothing() {
    let mut sim = four_blocks(&[Look::Volume]);
    sim.set(|view| view.volume.mode = VolumeMode::Composite);
    sim.send(|job| job.request.key.channel == 0);
    sim.arrive(0);
    for (dx, count, shown) in [(0.0, 48, 1), (9000.0, 0, 2), (-9000.0, 48, 1)] {
        sim.planner.gesture(0, Gesture::Pan { dx, dy: 0.0 });
        sim.plan();
        let report = &sim.last.report;
        assert_eq!((sim.report(0).channels[1].wanted, report.channels.len()), (count, shown));
    }
}

/// The bricks of coarse levels reach beyond the data. If only those are in sight, nothing is
/// missing either.
#[test]
fn next_to_the_data_no_channel_is_missing() {
    let mut sim = Simulation::new(stack(2, 1), &[Look::Volume], limits(256));
    sim.set(|view| view.volume.mode = VolumeMode::Composite);
    sim.send(|job| job.request.key.channel == 0);
    let mut last = 1;
    for _ in 0..60 {
        sim.planner.gesture(0, Gesture::Pan { dx: 0.0, dy: 8.0 });
        sim.plan();
        let is_beside = sim.report(0).channels[1].wanted == 0;
        last = if is_beside { 2 } else { 1 };
        assert_eq!(sim.last.report.channels.len(), last);
    }
    assert_eq!(last, 2);
}

/// Every ray looks at them together, with a program for so many. When one of them appears, nobody
/// has to wait for another program. The third gets its window late.
#[test]
fn matter_and_surfaces_need_one_program_for_all_channels() {
    for mode in [VolumeMode::Composite, VolumeMode::Surface] {
        let mut sim = three_channels(&[Look::Volume]);
        sim.set(|view| view.volume.mode = mode);
        let mut seen = Vec::new();
        for window in [None, Some(Window::new(0.0, 100.0))] {
            sim.set(|view| view.channels[2].window = window);
            sim.watch(1300.0, one_by_one, |sim| {
                let pass = &sim.last.frame.passes[0];
                assert_eq!(pass.channels.len(), 3);
                let mut has_values = [0, 1, 2].map(|channel| {
                    let mut pages = pages_of(pass, channel).flatten();
                    pages.any(|entry| entry.page() != Page::Missing)
                });
                has_values.sort_unstable();
                seen.push((has_values, sim.last.report.channels.len()));
            });
        }
        seen.dedup();
        let one = ([false, false, true], 1);
        let two = ([false, true, true], 2);
        assert_eq!(seen, [two, one, two, ([true; 3], 3)], "at first with holes");
    }
}

/// There a hole hides nothing, and each block is better than none.
#[test]
fn a_projection_shows_what_is_there_of_every_channel() {
    for mode in [VolumeMode::Maximum, VolumeMode::Mean] {
        let mut sim = three_channels(&[Look::Volume]);
        sim.set(|view| view.volume.mode = mode);
        sim.watch(1500.0, one_by_one, |sim| assert_eq!(drawn(sim), [3]));
        assert!(!has_hole(&sim, 0));
    }
}

/// A movement uncovers a place that the second channel lacks. To take it out of the rest of the
/// picture would be worse than a hole.
#[test]
fn a_channel_that_is_seen_stays_when_a_movement_uncovers_a_hole() {
    let mut sim = four_blocks(&[Look::Z]);
    sim.planner.gesture(0, Gesture::Zoom { factor: 6.0, x: 60.0, y: 60.0 });
    sim.settle();
    sim.planner.gesture(0, Gesture::Pan { dx: -500.0, dy: 0.0 });
    let mut holes = 0;
    let answer_ms = |job: &Job| if job.request.key.channel == 0 { 0.0 } else { 300.0 };
    sim.watch(1000.0, answer_ms, |sim| {
        assert_eq!(drawn(sim), [2]);
        holes += u32::from(sim.report(0).channels[0].covered && has_hole(sim, 0));
    });
    assert!(holes > 0, "it takes a while");
    assert!(!has_hole(&sim, 0));
}

/// Then there is nothing of it that could stay.
#[test]
fn a_channel_goes_when_nothing_of_it_is_left_in_sight() {
    let mut sim = four_blocks(&[Look::Z]);
    sim.planner.gesture(0, Gesture::Zoom { factor: 6.0, x: 60.0, y: 60.0 });
    sim.settle();
    assert_eq!(drawn(&sim), [2]);
    sim.planner.gesture(0, Gesture::Pan { dx: -1200.0, dy: 0.0 });
    let answer_ms = |job: &Job| 50.0 + 300.0 * f64::from(job.request.key.channel);
    assert_eq!(story(&mut sim, answer_ms, |_| ()), [0, 1, 2]);
}
