//! Channels that cannot be loaded, looked at with every refresh.
//!
//! A slice looks empty where one of its channels has a hole. A channel that is not there would
//! therefore hide all others.

use super::*;

/// What a pass has of one of its channels, level by level.
pub(super) fn pages_of(pass: &Pass, channel: usize) -> impl Iterator<Item = &[PageEntry]> {
    pass.windows.iter().map(move |window| {
        let size = window.stride() as usize;
        pass.pages[window.first as usize..].chunks(size).nth(channel).unwrap()
    })
}

/// Whether one of the channels that are drawn has nothing to show in some place.
pub(super) fn has_hole(sim: &Simulation, viewport: usize) -> bool {
    let pass = &sim.last.frame.passes[viewport];
    let is_whole = |pages: &[PageEntry]| pages.iter().all(|entry| entry.page() != Page::Unmapped);
    (0..pass.channels.len()).any(|channel| !pages_of(pass, channel).any(is_whole))
}

/// How many channels each viewport shows.
pub(super) fn drawn(sim: &Simulation) -> Vec<usize> {
    sim.last.frame.passes.iter().map(|pass| pass.channels.len()).collect()
}

/// Once a channel is there, it is seen, whatever is wrong with the other one.
fn is_seen(sim: &Simulation) {
    for (i, report) in sim.last.report.viewports.iter().enumerate() {
        if report.channels[0].covered {
            assert_eq!(sim.last.report.shown.time, sim.planner.view().unwrap().time);
            assert!(sim.last.report.channels.contains(&0));
            assert!(!has_hole(sim, i), "at {} ms: {report:?}", sim.now);
        }
    }
}

#[test]
fn a_channel_with_a_damaged_part_is_shown_all_the_same() {
    let mut sim = Simulation::new(stack(3, 1), &[Look::Z], limits(256));
    let every = [0, 1, 2].map(|channel| ChannelView {
        window: Some(Window::new(0.0, 100.0)),
        ..ChannelView::first(sim.planner.source().unwrap(), channel)
    });
    sim.set(|view| view.channels = every.to_vec());
    sim.settle();
    sim.broken = Some(|key| key.channel == 2 && key.coord[0] == 0);
    sim.scrub(5);
    sim.settle();
    let failed = [0, 1, 2].map(|channel| sim.report(0).channels[channel].failed > 0);
    assert_eq!(failed, [false, false, true], "{:?}", sim.report(0));
    assert_eq!((sim.shown(), &sim.last.report.channels[..]), (5, &[0, 1, 2][..]));
}

/// A slice looks empty where one of its channels has a hole, and a volume lets the ray through.
#[test]
fn a_channel_that_cannot_be_loaded_does_not_hide_the_others() {
    for look in [Look::Z, Look::Volume] {
        let mut sim = Simulation::new(stack(2, 1), &[look], limits(256));
        let is_drawn = |sim: &Simulation| {
            let pass = &sim.last.frame.passes[0];
            let holes = pass.pages.iter().filter(|entry| entry.page() == Page::Unmapped).count();
            (pass.channels.len(), holes == 0, holes == pass.pages.len(), sim.report(0).state)
        };
        sim.broken = Some(|_| true);
        sim.settle();
        assert_eq!(is_drawn(&sim), (2, false, true, State::Incomplete), "nobody is in the way");
        sim.broken = Some(|key| key.channel == 1);
        sim.planner.retry();
        sim.settle();
        assert_eq!(is_drawn(&sim), (1, true, false, State::Incomplete));
        let failed = [0, 1].map(|channel| sim.report(0).channels[channel].failed > 0);
        assert_eq!((failed, &sim.last.report.channels[..]), ([false, true], &[0][..]));
        sim.broken = None;
        sim.planner.retry();
        sim.settle();
        assert_eq!(is_drawn(&sim), (2, true, false, State::Complete));
    }
}

#[test]
fn a_lost_channel_never_hides_the_others() {
    for (failure, answer_ms) in [
        (Failure::Server, 30.0),
        (Failure::Server, 400.0),
        (Failure::Damaged, 30.0),
        (Failure::Damaged, 400.0),
    ] {
        let mut sim = Simulation::new(stack(2, 4), &[Look::Z], limits(256));
        sim.failure = failure;
        sim.broken = Some(|key| key.channel == 1);
        let watch = |sim: &mut Simulation| sim.watch(6000.0, |_| answer_ms, is_seen);
        watch(&mut sim);
        assert_eq!(sim.last.report.problem, Some(failure));
        sim.planner.gesture(0, Gesture::Zoom { factor: 4.0, x: 20.0, y: 15.0 });
        watch(&mut sim);
        sim.planner.gesture(0, Gesture::Pan { dx: -350.0, dy: 0.0 });
        watch(&mut sim);
        sim.scrub(40);
        watch(&mut sim);
        sim.set(|view| view.time = 2);
        watch(&mut sim);
        sim.planner.retry();
        watch(&mut sim);
        assert_eq!(sim.last.frame.passes[0].channels.len(), 1);
        // It comes back whole.
        sim.broken = None;
        sim.planner.retry();
        watch(&mut sim);
        assert_eq!((sim.report(0).state, sim.last.report.problem), (State::Complete, None));
        assert_eq!(sim.last.frame.passes[0].channels.len(), 2);
    }
}

/// The server says once that it cannot, and then nothing any more.
#[test]
fn a_lost_channel_is_not_waited_for_again() {
    let mut sim = Simulation::new(stack(2, 4), &[Look::Z], limits(256));
    sim.failure = Failure::Server;
    sim.broken = Some(|key| key.channel == 1);
    sim.watch(200.0, |_| 30.0, is_seen);
    sim.planner.retry();
    for time in [1, 2] {
        sim.set(|view| view.time = time);
        // Longer than the time point before stays on screen.
        let answer_ms = |job: &Job| if job.request.key.channel == 1 { f64::MAX } else { 400.0 };
        sim.watch(1000.0, answer_ms, is_seen);
        assert!(sim.report(0).channels[0].covered);
    }
}

/// Of the last time point, one channel was loaded before the connection was lost.
#[test]
fn a_channel_without_a_connection_does_not_hide_the_others() {
    let mut sim = Simulation::new(stack(2, 9), &[Look::Z], limits(256));
    let every = sim.planner.view().unwrap().channels.clone();
    for (time, count) in [(8, 1), (0, 2)] {
        sim.set(|view| {
            view.time = time;
            view.channels = every[..count].to_vec();
        });
        sim.settle();
    }
    sim.broken = Some(|_| true);
    sim.failure = Failure::Offline;
    sim.set(|view| view.time = 8);
    // Until the first request has failed, the other one is only late.
    sim.watch(100.0, |_| 30.0, |_| ());
    sim.watch(9000.0, |_| 30.0, is_seen);
    assert_eq!((sim.report(0).channels[0].covered, sim.last.report.shown.time), (true, 8));
    assert_eq!(sim.last.report.problem, Some(Failure::Offline));
    sim.broken = None;
    sim.watch(6000.0, |_| 30.0, is_seen);
    assert_eq!((sim.report(0).state, sim.last.report.problem), (State::Complete, None));
}

/// Its channels have nothing in common with those of the file before.
#[test]
fn in_the_next_file_no_channel_is_lost() {
    // In both slices, and in one of them.
    let everywhere: fn(&BrickKey) -> bool = |key| key.channel == 1;
    for (broken, left) in
        [(everywhere, [1, 1]), (|key| key.channel == 1 && key.coord[2] == 0, [2, 1])]
    {
        let mut sim = Simulation::new(stack(2, 1), &[Look::Z, Look::X], limits(256));
        sim.broken = Some(broken);
        sim.settle();
        assert_eq!(drawn(&sim), left);
        let view = sim.planner.view().unwrap().clone();
        sim.planner.open(stack(2, 1)).unwrap();
        sim.planner.set_view(&view);
        sim.plan();
        assert_eq!((drawn(&sim), &sim.last.report.channels[..]), (vec![2, 2], &[0, 1][..]));
    }
}

/// Somebody jumps from one time point to the next before it has arrived. The server refuses the
/// lost channel sooner than it sends the other one.
#[test]
fn a_lost_channel_holds_nobody_up() {
    let late_refreshes = |is_lost: bool| {
        let loading = LoadLimits { jobs: 24, bytes: 64 << 20 };
        let limits = Limits { loading, ..limits(256) };
        let mut sim = Simulation::new(stack(2, 48), &[Look::Z], limits);
        if is_lost {
            sim.broken = Some(|key| key.channel == 1);
            sim.failure = Failure::Server;
        } else {
            sim.set(|view| view.channels.truncate(1));
        }
        sim.watch(6000.0, |_| 30.0, is_seen);
        let mut late = 0;
        for i in 1..48 {
            let time = 7 * i % 48;
            sim.set(|view| view.time = time);
            let answer_ms = |job: &Job| if job.request.key.channel == 1 { 30.0 } else { 300.0 };
            sim.watch(100.0, answer_ms, |sim| {
                late += u32::from(sim.last.report.shown.time != time);
            });
        }
        late
    };
    let [lost, switched_off] = [true, false].map(late_refreshes);
    assert!(lost <= switched_off, "{lost} instead of {switched_off}");
}

/// Coarser data stands in for what is lost.
#[test]
fn a_channel_without_its_finer_levels_is_not_lost() {
    let mut sim = Simulation::new(stack(2, 1), &[Look::Z], limits(256));
    sim.broken = Some(|key| key.channel == 1 && key.level < 3);
    sim.settle();
    let state = (sim.last.frame.passes[0].channels.len(), has_hole(&sim, 0), sim.report(0).state);
    assert_eq!(state, (2, false, State::Incomplete));
}

/// No level is complete. The left half of the coarser one is lost too, and the right one is seen.
#[test]
fn what_stands_in_has_a_range_even_if_it_has_holes() {
    let mut info = source(UVec3::new(1024, 768, 1), &[UVec3::ONE, UVec3::new(2, 2, 1)]);
    for level in &mut info.levels {
        level.chunk = ChunkShape { x: 256, y: 256, z: 1, c: 1, t: 1 };
    }
    let mut sim = Simulation::new(info, &[Look::Z], limits(256));
    sim.dense = true;
    sim.planner.gesture(0, Gesture::Zoom { factor: 3.0, x: 200.0, y: 150.0 });
    sim.broken = Some(|key| key.level == 0 || key.coord[0] == 0);
    sim.settle();
    let ChannelReport { wanted, failed, covered, range, .. } = sim.report(0).channels[0];
    assert_eq!((sim.report(0).detail.level, failed, covered), (0, wanted, false));
    assert_eq!(range, Some([0.0, 90.0]));
}

/// Then nothing of it is missing.
#[test]
fn a_channel_that_is_out_of_sight_is_not_lost() {
    let mut sim = Simulation::new(stack(2, 1), &[Look::Volume], limits(256));
    sim.broken = Some(|key| key.channel == 1);
    sim.settle();
    assert_eq!(sim.last.report.channels, [0]);
    sim.planner.gesture(0, Gesture::Pan { dx: 9000.0, dy: 0.0 });
    sim.settle();
    assert_eq!((&sim.last.report.channels[..], sim.last.report.problem), (&[0, 1][..], None));
}

/// Blue was pushed out of memory, and the server cannot send it again at the moment.
#[test]
fn a_colour_picture_does_not_go_on_without_one_of_its_colours() {
    let mut info = stack(3, 1);
    info.semantics = Semantics::Rgb;
    let mut sim = Simulation::new(info, &[Look::Z], limits(256));
    sim.plan();
    let range = Some((1.0, 1.0));
    let stats = BrickStats { range, has_missing: false, absent: false, parts: 0 };
    for job in mem::take(&mut sim.open) {
        let (block, bricks) = (job.request.key, job.request.shape.bricks);
        let coord = (UVec3::from(block.coord) * bricks).to_array();
        let red = BrickKey { time: 0, channel: 0, level: block.level, coord };
        let green = BrickKey { channel: 1, ..red };
        sim.planner.arrived(&job, &[(red, stats), (green, stats)], sim.now);
    }
    sim.plan();
    for job in mem::take(&mut sim.open) {
        sim.planner.failed(job.id, Failure::Server, sim.now);
    }
    sim.plan();
    assert_eq!(sim.last.report.problem, Some(Failure::Server));
    assert_eq!(sim.last.report.channels, [0, 1, 2]);
}

/// The others would become finer when it goes, and coarser again as soon as it is back.
#[test]
fn a_lost_channel_keeps_its_share_of_the_memory() {
    let level = |broken: Option<fn(&BrickKey) -> bool>, count: usize| {
        let mut sim = Simulation::new(stack(2, 1), &[Look::Volume], limits(8));
        sim.set(|view| view.channels.truncate(count));
        sim.broken = broken;
        sim.settle();
        (sim.last.frame.passes[0].channels.len(), sim.report(0).detail.level)
    };
    assert_eq!(level(None, 2), (2, 2));
    assert_eq!(level(Some(|key| key.channel == 1), 2), (1, 2));
    assert_eq!(level(None, 1), (1, 1), "switched off");
}

/// Slices across x are cut from cubes here. The first of them along z holds all that is in sight.
#[test]
fn a_channel_that_is_lost_in_one_viewport_is_shown_in_the_others() {
    for looks in [[Look::Z, Look::X], [Look::X, Look::Z]] {
        let mut sim = Simulation::new(stack(2, 1), &looks, limits(256));
        sim.broken = Some(|key| key.channel == 1 && key.coord[2] == 0);
        sim.watch(1000.0, |_| 30.0, is_seen);
        let drawn = [0, 1].map(|i| sim.last.frame.passes[i].channels.len());
        assert_eq!(drawn, looks.map(|look| if look == Look::Z { 2 } else { 1 }));
        assert_eq!(sim.last.report.channels, [0, 1]);
    }
}

/// The connection goes while another time point loads. By then the slice across z has all of it,
/// and the one across x only the first channel.
#[test]
fn without_a_connection_every_slice_shows_what_it_has() {
    let mut sim = Simulation::new(stack(3, 9), &[Look::Z, Look::X], limits(256));
    sim.settle();
    sim.set(|view| view.time = 8);
    sim.plan();
    let is_sent = |job: &Job| {
        job.request.brick == BrickShape::planar(Axis::Z) || job.request.key.channel == 0
    };
    sim.send(is_sent);
    sim.failure = Failure::Offline;
    sim.broken = Some(|_| true);
    sim.watch(300.0, |_| 30.0, |_| ());
    sim.watch(4000.0, |_| 30.0, is_seen);
    assert_eq!((drawn(&sim), sim.last.report.problem), (vec![3, 1], Some(Failure::Offline)));
    // It comes back, and the others arrive one after the other.
    sim.broken = None;
    let answer_ms = |job: &Job| 30.0 + 400.0 * f64::from(job.request.key.channel);
    sim.watch(9000.0, answer_ms, is_seen);
    assert_eq!((drawn(&sim), sim.last.report.problem), (vec![3, 3], None));
}

/// The last picture stays for as long as they do not stop. Nothing else is there.
#[test]
fn without_a_connection_nobody_who_goes_on_sees_holes() {
    let mut sim = Simulation::new(stack(2, 48), &[Look::Z, Look::X], limits(256));
    sim.settle();
    sim.failure = Failure::Offline;
    sim.broken = Some(|_| true);
    for time in 1..48 {
        sim.set(|view| view.time = time);
        sim.watch(100.0, |_| 30.0, |sim| assert!(!has_hole(sim, 0) && !has_hole(sim, 1)));
    }
    sim.watch(300.0, |_| 30.0, |_| ());
    assert!(has_hole(&sim, 0) && has_hole(&sim, 1), "an empty place tells that nothing is there");
}

/// The server has a part of it again.
#[test]
fn a_channel_does_not_come_back_to_a_slice_with_holes() {
    let mut sim = Simulation::new(stack(2, 1), &[Look::Z, Look::X], limits(256));
    sim.failure = Failure::Server;
    // All that the slice across x needs, and then some of it at every level.
    sim.broken = Some(|key| key.channel == 1 && key.coord[2] == 0);
    sim.watch(5000.0, |_| 30.0, is_seen);
    assert_eq!(drawn(&sim), [2, 1]);
    sim.broken = Some(|key| key.channel == 1 && key.coord[2] == 0 && key.coord[1] == 0);
    sim.planner.retry();
    sim.watch(3000.0, |_| 30.0, is_seen);
    assert_eq!((drawn(&sim), sim.report(1).channels[1].range.is_some()), (vec![2, 1], true));
    sim.watch(2000.0, |_| 30.0, |_| ());
    assert_eq!((drawn(&sim), has_hole(&sim, 1)), (vec![2, 2], true), "the rest is given up");
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 40, ..ProptestConfig::default() })]

    /// Whatever was lost before: at rest the same channels are shown as if somebody had come here
    /// at once.
    #[test]
    fn at_rest_nothing_depends_on_what_was_lost_before(
        steps in prop::collection::vec(step(), 1..60),
        failure in prop_oneof![Just(Failure::Server), Just(Failure::Damaged)],
        time in 0_u32..4,
    ) {
        let info = stack(3, 4);
        let every = [0, 1, 2].map(|channel| ChannelView {
            window: Some(Window::new(0.0, 100.0)),
            ..ChannelView::first(&info, channel)
        });
        let start = || {
            let mut sim = Simulation::new(info.clone(), &[Look::Z], limits(256));
            sim.failure = failure;
            // One of them always, and one at a single time point.
            sim.broken = Some(|key| key.channel == 1 || (key.channel == 2 && key.time == 2));
            sim
        };
        let mut sim = start();
        for step in steps {
            sim.take(step, &every);
            sim.plan();
        }
        sim.set(|view| view.time = time);
        sim.planner.retry();
        sim.settle();
        let mut fresh = start();
        fresh.planner.set_stage(sim.planner.stage().clone());
        fresh.planner.set_view(sim.planner.view().unwrap());
        for report in &sim.last.report.viewports {
            let place = Gesture::Place { camera: report.camera, fitted: report.fitted };
            fresh.planner.gesture(report.id, place);
        }
        fresh.settle();
        let shown = |sim: &Simulation| {
            let passes = &sim.last.frame.passes;
            let drawn = passes.iter().map(|pass| pass.channels.clone()).collect::<Vec<_>>();
            (drawn, sim.last.report.channels.clone(), sim.last.report.problem)
        };
        prop_assert_eq!(shown(&sim), shown(&fresh));
    }
}
