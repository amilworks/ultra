//! Volumes that are mostly empty.

use std::{cell::RefCell, collections::BTreeSet};

use lens_core::BlockRequest;

use super::*;
use crate::{frame::PageWindow, quick::hash};

/// 1024³ samples in blocks of one brick. With 288 MiB there is room for 576 bricks: all 512 of
/// level 1, but not the 4,096 of level 0.
fn cube(times: u32) -> SourceInfo {
    let mut info = source(UVec3::splat(1024), &ROUND);
    info.times = times;
    info
}

fn memory() -> Limits {
    limits(288)
}

fn in_channels(mut info: SourceInfo, count: usize) -> SourceInfo {
    info.channels.resize(count, info.channels[0].clone());
    info
}

const KEY: BrickKey = BrickKey { time: 0, channel: 0, level: 0, coord: [0; 3] };

const NOTHING: BrickStats =
    BrickStats { range: Some((0.0, 0.0)), has_missing: false, absent: false, parts: 0 };
const VARIED: BrickStats = BrickStats { range: Some((0.0, 90.0)), parts: 255, ..NOTHING };

/// What is in a file in which these bricks of level 0 vary, and of them these so much that coarser
/// levels show it.
fn content(
    varies: impl Fn(&BrickKey) -> bool + 'static,
    is_seen: impl Fn(&BrickKey) -> bool + 'static,
) -> Content {
    fn parts(is_seen: &dyn Fn(&BrickKey) -> bool, key: &BrickKey) -> u8 {
        let below = |part: u32| {
            let step = UVec3::new(part, part >> 1, part >> 2) & 1;
            let coord = (UVec3::from(key.coord) * 2 + step).to_array();
            let below = BrickKey { level: key.level - 1, coord, ..*key };
            if below.level == 0 { is_seen(&below) } else { parts(is_seen, &below) > 0 }
        };
        (0..8).filter(|part| below(*part)).map(|part| 1 << part).sum()
    }
    Rc::new(move |key| match key.level {
        0 if varies(key) => VARIED,
        0 => NOTHING,
        _ => match parts(&is_seen, key) {
            0 => NOTHING,
            parts => BrickStats { parts, ..VARIED },
        },
    })
}

/// The same, but no coarser level shows any of it. By chance, nothing is in the sample of 32 bricks
/// either.
fn hidden(varies: impl Fn(&BrickKey) -> bool + 'static) -> Content {
    let sample = RefCell::new(BTreeSet::new());
    Rc::new(move |key| {
        let mut sample = sample.borrow_mut();
        if key.level == 0 && sample.len() < 32 {
            sample.insert(key.coord);
        }
        let is_full = key.level == 0 && !sample.contains(&key.coord) && varies(key);
        if is_full { VARIED } else { NOTHING }
    })
}

/// 128 of 4,096.
fn is_wall(BrickKey { coord: [x, y, z], .. }: &BrickKey) -> bool {
    x + y == 15 && *z < 8
}

fn simulate(info: SourceInfo, looks: &[Look], limits: Limits, content: Content) -> Simulation {
    let mut sim = Simulation::new(info, looks, limits);
    sim.content = Some(content);
    sim.set(|view| view.volume.detail = Detail::Full);
    sim
}

impl Simulation {
    /// Lets everything arrive, all that is on its way at once, and calls `look` after every plan.
    /// Returns what was asked for.
    fn rush(&mut self, mut look: impl FnMut(&Self)) -> Vec<BlockRequest> {
        let mut asked = Vec::new();
        for _ in 0..5000 {
            self.plan();
            look(self);
            asked.extend(self.last.start.iter().map(|job| job.request));
            if self.open.is_empty() && self.last.wake.is_none() {
                return asked;
            }
            (0..self.open.len()).for_each(|_| self.arrive(0));
        }
        panic!("never settles: {:?}", self.last.report);
    }

    /// Plans once, and lets everything arrive that is on its way then.
    fn turn(&mut self) {
        self.plan();
        (0..self.open.len()).for_each(|_| self.arrive(0));
    }

    /// Does so until something is true.
    fn turn_until(&mut self, is_so: impl Fn(&Self) -> bool) {
        for _ in 0..1000 {
            self.turn();
            if is_so(self) {
                return;
            }
        }
        panic!("it never is: {:?}", self.last.report);
    }

    /// How far the volume is, which is the last viewport, and its level.
    fn volume(&self) -> (State, u32) {
        let report = self.last.report.viewports.last().unwrap();
        (report.state, report.detail.level)
    }
}

/// Whether a request brings something of the finest level of a volume.
fn is_finest(job: &Job) -> bool {
    job.request.brick == BrickShape::CUBE && job.request.key.level == 0
}

fn of_level(asked: &[BlockRequest], level: u32) -> usize {
    asked.iter().filter(|request| request.key.level == level).count()
}

#[test]
fn a_mostly_empty_volume_is_shown_one_level_finer() {
    let content = content(is_wall, is_wall);
    let mut sim = simulate(cube(1), &[Look::Volume], memory(), content);
    let mut steps = Vec::new();
    let asked = sim.rush(|sim| {
        let (state, level) = sim.volume();
        steps.push((state, level, sim.report(0).detail.limited));
        let is_early = level == 1 && sim.missing(0) > 0;
        assert!(!is_early || sim.last.start.iter().all(|job| job.request.key.level > 0));
    });
    steps.dedup();
    // Nobody is told that the coarser one is all there is.
    let expected = [
        (State::Loading, 1, true),
        (State::Preview, 1, true),
        (State::Preview, 0, false),
        (State::Complete, 0, false),
    ];
    assert_eq!(steps, expected);
    // Also what looks empty from afar. After a sample of that, all that does not comes first.
    assert_eq!((sim.report(0).channels[0].wanted, of_level(&asked, 0)), (4096, 4096));
    let finest = asked.iter().filter(|request| request.key.level == 0);
    let is_empty: Vec<_> =
        finest.map(|request| !is_wall(&BrickKey { coord: request.key.coord, ..KEY })).collect();
    assert!(is_empty[..32].iter().all(|is_empty| *is_empty));
    assert!(!is_empty[32..32 + 128].iter().any(|is_empty| *is_empty));
}

/// They tell where something is. Beside level 1 there is room for as much again.
#[test]
fn a_dense_volume_with_halved_levels_loads_nothing_but_a_level_that_fits() {
    let content = content(|_| true, |_| true);
    let mut sim = simulate(cube(1), &[Look::Volume], limits(512), content);
    let asked = sim.rush(|_| {});
    assert_eq!((sim.volume(), of_level(&asked, 0)), ((State::Complete, 1), 0));
    assert!(sim.report(0).detail.limited);
}

/// The sample has 32 blocks, or as many as fit into a quarter of the memory.
#[test]
fn small_things_that_no_average_shows_keep_the_level() {
    for (edge, blocks) in [(64, 32), (256, 2)] {
        let mut info = cube(1);
        for level in &mut info.levels {
            level.chunk = ChunkShape { x: edge, y: edge, z: edge, c: 1, t: 1 };
        }
        let limits = Limits { block_bytes: 32 << 20, ..memory() };
        let mut sim = simulate(info, &[Look::Volume], limits, content(|_| true, |_| false));
        let asked = sim.rush(|_| {});
        assert_eq!((sim.volume(), of_level(&asked, 0)), ((State::Complete, 1), blocks));
        for _ in 0..200 {
            sim.plan();
            assert!(sim.last.start.is_empty());
        }
    }
}

/// They share its bricks, so there is still room for a level that just fits.
#[test]
fn slices_that_are_cut_from_a_volume_leave_it_its_memory() {
    let content = hidden(|key| UVec3::from(key.coord).cmplt(UVec3::new(10, 10, 16)).all());
    let info = with_flat_chunks(cube(1));
    let mut sim = simulate(info, &[Look::Volume], limits(1024), content);
    sim.rush(|_| {});
    assert_eq!(sim.volume(), (State::Complete, 0));
    sim.planner.set_stage(stage(&[Look::Volume, Look::X, Look::Y]));
    sim.rush(|sim| {
        let shown = [0, 1, 2].map(|at| (sim.report(at).state, sim.report(at).detail.level));
        assert_eq!(shown, [(State::Complete, 0); 3]);
    });
}

/// All of a level is loaded, in all channels, before it is known that nothing is there.
#[test]
fn a_level_with_more_than_eight_times_the_memory_is_not_tried() {
    for channels in [1, 2] {
        let level = |mib| {
            let info = in_channels(cube(1), channels);
            let limits = limits(mib * channels as u64);
            let mut sim = simulate(info, &[Look::Volume], limits, content(|_| false, |_| false));
            sim.rush(|_| {});
            sim.volume()
        };
        assert_eq!([256, 248].map(level), [(State::Complete, 0), (State::Complete, 1)]);
    }
}

/// A plan looks at all of them, for every refresh of the screen.
#[test]
fn a_level_with_too_many_bricks_is_not_tried() {
    let level = |layers: u32| {
        let info = in_channels(source(UVec3::new(1024, 1024, 64 * layers), &ROUND), 2);
        let mut sim = simulate(info, &[Look::Volume], limits(1024), content(is_wall, is_wall));
        sim.rush(|_| {});
        sim.volume()
    };
    assert_eq!([16, 17].map(level), [(State::Complete, 0), (State::Complete, 1)]);
}

/// Only some of what is missing is claimed at a time. What is there stays all the same, also if
/// somebody turns the volume, so that other bricks come first, and goes through many slices.
#[test]
fn what_has_arrived_of_a_sparse_level_stays() {
    // Small things at one end of the volume. The slices behind them are full.
    let varies = |BrickKey { coord: [x, _, z], .. }: &BrickKey| *z > 15 || *z == 0 && *x < 8;
    let looks = [Look::Z, Look::Volume];
    let mut sim = simulate(cube(1), &looks, memory(), content(varies, |_| false));
    let cubes = |sim: &Simulation| -> BTreeSet<_> {
        let ids = sim.places.values().filter(|(brick, _)| *brick == BrickShape::CUBE);
        ids.map(|(_, key)| key.coord).collect()
    };
    sim.turn_until(|sim| cubes(sim).len() >= 16);
    let before = cubes(&sim);
    sim.planner.gesture(1, Gesture::Look { from: Viewpoint::Side });
    for z in 16..166 {
        sim.scrub(z);
        (0..3).for_each(|_| sim.turn());
    }
    assert_eq!(sim.volume(), (State::Preview, 0));
    assert!(cubes(&sim).is_superset(&before));
}

/// What is guessed has to fit into three quarters of the memory: 432 bricks. Four of these layers
/// need 290 with those of the coarser levels, and five need 370. Beside them, one brick in 33 is
/// taken to be full.
#[test]
fn a_level_that_may_not_fit_is_not_tried() {
    let level = |layers: u32| {
        let is_full =
            move |key: &BrickKey| UVec3::from(key.coord).cmplt(UVec3::new(8, 8, layers)).all();
        let content = content(is_full, is_full);
        let mut sim = simulate(cube(1), &[Look::Volume], memory(), content);
        sim.rush(|_| {});
        sim.volume()
    };
    assert_eq!([4, 5].map(level), [(State::Complete, 0), (State::Complete, 1)]);
}

/// It is only given up if all of the memory is not enough. That most of what comes first is full
/// says nothing about the rest: the middle comes first.
#[test]
fn a_level_that_just_fits_after_all_stays() {
    let content = hidden(|key| key.coord.iter().all(|at| (4..12).contains(at)));
    let mut sim = simulate(cube(1), &[Look::Volume], limits(264), content);
    let mut levels = Vec::new();
    sim.rush(|sim| levels.push(sim.volume().1));
    levels.dedup();
    let bricks = sim.places.len();
    assert!((397..528).contains(&bricks), "{bricks}");
    assert_eq!((levels, sim.volume().0), (vec![1, 0], State::Complete));
}

/// Also if its bricks have to go afterwards.
#[test]
fn a_level_that_does_not_fit_after_all_is_given_up_once() {
    let mut sim = simulate(cube(2), &[Look::Volume], memory(), hidden(|_| true));
    let mut go = |time| {
        sim.set(|view| view.time = time);
        let mut levels = Vec::new();
        let asked = sim.rush(|sim| levels.push(sim.volume().1));
        levels.dedup();
        assert_eq!(sim.volume().0, State::Complete);
        for _ in 0..200 {
            sim.plan();
            assert!(sim.last.start.is_empty());
        }
        (levels, of_level(&asked, 0))
    };
    for time in 0..2 {
        let (levels, asked) = go(time);
        assert_eq!(levels, [1, 0, 1]);
        assert!(asked <= 32 + 576 + 6, "{asked}");
    }
    assert_eq!(go(0), (vec![1], 0));
}

/// Opens a source of which only the first time point and the first channel are mostly empty, and
/// goes on to something that does not fit. Returns how many blocks are loaded for nothing.
fn lost_blocks(
    info: SourceInfo,
    limits: Limits,
    content: Content,
    change: impl Fn(&mut View),
) -> usize {
    let mut sim = simulate(info, &[Look::Volume], limits, content);
    let all = sim.planner.view().unwrap().channels.clone();
    sim.set(|view| view.channels.truncate(1));
    sim.rush(|_| {});
    assert_eq!(sim.volume(), (State::Complete, 0));
    sim.set(|view| {
        view.channels = all.clone();
        change(view);
    });
    let asked = sim.rush(|_| {});
    assert_eq!(sim.volume(), (State::Complete, 1));
    of_level(&asked, 0)
}

/// No coarser level shows what is in the second one.
#[test]
fn a_time_point_that_does_not_fit_costs_a_sample() {
    let content = content(|key| key.time == 1, |_| false);
    let lost = lost_blocks(cube(2), memory(), content, |view| view.time = 1);
    assert_eq!(lost, 32);
}

/// Levels that are four times coarser do not tell what varies in the finer one.
#[test]
fn a_channel_that_does_not_fit_costs_a_sample() {
    let shown = ChannelInfo { active: Some(true), ..ChannelInfo::default() };
    let steps = [UVec3::ONE, UVec3::splat(4), UVec3::splat(16)];
    for factors in [&ROUND[..], &steps] {
        let mut info = source(UVec3::splat(1024), factors);
        info.channels = vec![shown.clone(); 2];
        let is_halved = factors.len() > 3;
        let content: Content = Rc::new(move |key| {
            let varies = key.channel == 1 && (key.level == 0 || !is_halved);
            if varies { VARIED } else { NOTHING }
        });
        assert_eq!(lost_blocks(info, limits(576), content, |_| {}), 32);
    }
}

/// Nobody can say what is in it. It counts like one that is full.
#[test]
fn a_volume_is_shown_finer_although_some_of_it_is_damaged() {
    let content = content(|_| false, |_| false);
    let mut sim = simulate(cube(1), &[Look::Volume], memory(), content);
    // The sample has the bricks with the smallest numbers.
    sim.broken = Some(|key| key.level == 0 && hash(key.coord) < u64::MAX / 2048);
    sim.rush(|_| {});
    assert_eq!(sim.report(0).channels[0].failed, 2);
    assert_eq!(sim.volume(), (State::Incomplete, 0));
}

/// The finest level that is drawn at each place of level 0.
fn drawn(pass: &Pass) -> Vec<Option<u32>> {
    let places = (0..4096).map(|i| UVec3::new(i % 16, i / 16 % 16, i / 256));
    let is_drawn = |window: &PageWindow, at: UVec3| {
        let entry = window.index(0, at >> window.level).map(|i| pass.pages[i as usize]);
        entry.is_some_and(|entry| entry.page() != Page::Unmapped)
    };
    let finest = |at| pass.windows.iter().find(|window| is_drawn(window, at));
    places.map(|at| finest(at).map(|window| window.level)).collect()
}

#[test]
fn while_a_finer_level_loads_nothing_gets_coarser() {
    let content = content(is_wall, is_wall);
    let mut sim = simulate(cube(1), &[Look::Volume], memory(), content);
    let mut before = vec![Some(9); 4096];
    let mut changes = 0;
    sim.rush(|sim| {
        let pass = &sim.last.frame.passes[0];
        let now = drawn(pass);
        if now.iter().all(|level| level.is_some()) {
            assert!(now.iter().zip(&before).all(|(now, before)| now <= before));
            // Nobody sees what lies behind a complete level.
            assert_eq!(pass.windows.last().map(|window| window.level), *now.iter().max().unwrap());
            changes += usize::from(now != before);
            before = now;
        }
    });
    assert!(changes > 50, "it gets finer step by step, not in {changes}");
    assert!(before.iter().all(|level| *level == Some(0)));
}

#[test]
fn the_next_time_point_keeps_the_level() {
    let varies = |key: &BrickKey| is_wall(key) || key.time == 20;
    // With less memory, not even level 1 would fit if it were full.
    for (mib, levels) in [(288, vec![1, 0]), (256, vec![2, 1, 0])] {
        let mut sim = simulate(cube(30), &[Look::Volume], limits(mib), content(varies, varies));
        sim.rush(|_| {});
        let mut levels_at = |time| {
            sim.set(|view| view.time = time);
            let mut seen = Vec::new();
            let asked = sim.rush(|sim| seen.push(sim.volume().1));
            seen.dedup();
            assert_eq!(sim.volume().0, State::Complete);
            // Nobody knows what the others are like.
            let mut finer = asked.iter().filter(|request| request.key.level < levels[0]);
            assert!(finer.all(|request| request.key.time == time));
            seen
        };
        assert_eq!(levels_at(1), [0]);
        assert_eq!(levels_at(20), [0, levels[0]], "nothing is empty there");
        assert_eq!(levels_at(21), levels);
    }
}

/// What is on screen does not get worse because somebody has to sign in again.
/// A step that plays is gone before more of it could arrive, and the next ones need the memory. The
/// volume beside slices that play stands still.
#[test]
fn while_time_plays_a_volume_is_no_finer_than_its_size_allows() {
    let limits = Limits { gpu_bytes: 768 << 20, ..memory() };
    let mut sim = simulate(cube(3), &[Look::Z, Look::Volume], limits, content(is_wall, is_wall));
    sim.rush(|_| {});
    assert_eq!(sim.volume(), (State::Complete, 0));
    sim.set(|view| view.playing = Some(Playing::Z));
    sim.rush(|sim| assert_eq!(sim.volume().1, 0));
    sim.set(|view| view.playing = Some(Playing::Time));
    let asked = sim.rush(|sim| assert_eq!(sim.volume().1, 1));
    let finest = asked.iter().filter(|request| request.brick == BrickShape::CUBE);
    assert_eq!(finest.filter(|request| request.key.level == 0).count(), 0);
    sim.set(|view| view.playing = None);
    sim.rush(|_| {});
    assert_eq!(sim.volume(), (State::Complete, 0));
}

#[test]
fn the_level_stays_when_nothing_more_arrives() {
    let mut sim = simulate(cube(1), &[Look::Volume], memory(), content(is_wall, is_wall));
    sim.failure = Failure::SignedOut;
    sim.turn_until(|sim| sim.volume().1 == 0);
    sim.broken = Some(|_| true);
    sim.rush(|sim| assert_eq!(sim.volume().1, 0));
    assert_eq!(sim.volume(), (State::Incomplete, 0));
    sim.broken = None;
    sim.planner.retry();
    sim.rush(|sim| assert_eq!(sim.volume().1, 0));
    assert_eq!(sim.volume(), (State::Complete, 0));
}

/// What is missing counts as if it took memory. Without a limit, a sparse level would get all of it
/// until most of its bricks have arrived.
#[test]
fn the_next_slices_have_room_beside_a_sparse_volume() {
    let looks = [Look::Z, Look::Volume];
    let mut sim = simulate(cube(1), &looks, memory(), content(is_wall, is_wall));
    // None of these slices is there when the level begins.
    sim.turn_until(|sim| sim.volume() == (State::Preview, 0));
    sim.scrub(700);
    let mut begun = 0;
    sim.rush(|sim| {
        if sim.volume() != (State::Preview, 0) {
            return;
        }
        begun += 1;
        let level = sim.report(0).detail.level;
        let atlas = sim.planner.atlas.as_ref().unwrap();
        for (i, z) in (0..4_u32).flat_map(|i| [698, 701, 706].map(|z| (i, z >> level))) {
            let id =
                (BrickShape::planar(Axis::Z), BrickKey { level, coord: [i % 2, i / 2, z], ..KEY });
            assert!(atlas.get(&id).is_some() || atlas.awaits(&id), "{id:?}");
        }
    });
    assert!(begun > 50);
}

/// Otherwise nothing would be there at the next step of somebody who plays a time series.
#[test]
fn the_next_time_points_have_room_beside_a_sparse_level() {
    let mut sim = simulate(cube(30), &[Look::Volume], memory(), content(is_wall, is_wall));
    sim.rush(|_| {});
    sim.set(|view| view.time = 1);
    let mut begun = 0;
    sim.rush(|sim| {
        if sim.last.report.shown.time == 0 || sim.volume() != (State::Preview, 0) {
            return;
        }
        begun += 1;
        let atlas = sim.planner.atlas.as_ref().unwrap();
        for (time, i) in (2..8).flat_map(|time| (0..8_u32).map(move |i| (time, i))) {
            let coord = [i % 2, i / 2 % 2, i / 4];
            let id = (BrickShape::CUBE, BrickKey { time, level: 3, coord, ..KEY });
            assert!(atlas.get(&id).is_some() || atlas.awaits(&id), "{id:?}");
        }
        // The next one is there at the level that fits before anything finer is asked for, and
        // stays.
        if sim.open.iter().any(is_finest) {
            for i in 0..512_u32 {
                let coord = [i % 8, i / 8 % 8, i / 64];
                let id = (BrickShape::CUBE, BrickKey { time: 2, level: 1, coord, ..KEY });
                assert!(atlas.get(&id).is_some(), "{id:?}");
            }
        }
    });
    assert!(begun > 50);
}

#[test]
fn a_finer_level_takes_no_room_from_a_full_time_point_that_comes_next() {
    let varies = |key: &BrickKey| is_wall(key) || key.time == 5;
    for (before, now) in [(3, 4), (7, 6)] {
        let mut sim = simulate(cube(9), &[Look::Volume], memory(), content(varies, varies));
        for (time, level) in [(before, 0), (now, 1)] {
            sim.set(|view| view.time = time);
            sim.rush(|_| {});
            assert_eq!(sim.volume(), (State::Complete, level), "at {time}");
        }
        let next = sim.places.values().filter(|(_, key)| (key.time, key.level) == (5, 1));
        assert_eq!(next.count(), 512);
    }
}

/// Where the first brick of a level at a time point is among those that were asked for.
fn first(asked: &[BlockRequest], time: u32, level: u32) -> usize {
    let is_it = |request: &BlockRequest| (request.key.time, request.key.level) == (time, level);
    asked.iter().position(is_it).unwrap()
}

/// What is further on would only have to go again, because this level needs the room.
#[test]
fn a_finer_level_comes_after_the_next_time_point_and_before_those_after_it() {
    let mut sim = simulate(cube(30), &[Look::Volume], memory(), content(is_wall, is_wall));
    sim.rush(|_| {});
    sim.set(|view| view.time = 1);
    let asked = sim.rush(|_| {});
    let order = [(1, 1), (2, 1), (1, 0), (3, 1)].map(|(time, level)| first(&asked, time, level));
    assert!(order.is_sorted(), "{order:?}");
}

/// Then it is known from the beginning that the finer level fits, and some of it is there.
#[test]
fn the_next_time_point_comes_first_on_the_way_back_too() {
    let mut sim = simulate(cube(30), &[Look::Volume], memory(), content(is_wall, is_wall));
    sim.set(|view| view.time = 2);
    sim.turn_until(|sim| sim.volume() == (State::Preview, 0));
    sim.set(|view| view.time = 20);
    sim.rush(|_| {});
    sim.set(|view| view.time = 2);
    let asked = sim.rush(|_| {});
    assert!(first(&asked, 1, 1) < first(&asked, 2, 0));
}

/// Nothing of such a level is loaded ahead. If all of it had to have room there, this one would
/// arrive brick by brick.
#[test]
fn the_next_time_point_keeps_no_room_for_a_finer_level() {
    // Not even level 1 would fit if it were full.
    let mut sim = simulate(cube(30), &[Look::Volume], limits(256), content(is_wall, is_wall));
    sim.rush(|_| {});
    sim.set(|view| view.time = 1);
    let mut plans = 0;
    sim.rush(|_| plans += 1);
    assert_eq!(sim.volume(), (State::Complete, 0));
    assert!(plans < 2000, "{plans} for 4,096 bricks");
}

/// Somebody goes a step on and back while a level loads. What is there of it leaves no room for the
/// time point that comes next on the way back. Nobody waits for that, nor for a damaged block.
#[test]
fn all_of_a_level_arrives_although_the_next_time_point_finds_no_room() {
    let mut info = source(UVec3::splat(512), &ROUND[..3]);
    info.times = 30;
    let content: Content = Rc::new(|key| {
        let is_middle = key.coord.iter().all(|at| (2..6).contains(at));
        // The sample has the bricks with the smallest numbers.
        let is_sampled = hash(key.coord) < u64::MAX / 10;
        match key.level {
            0 if is_middle && !is_sampled => VARIED,
            2 => BrickStats { parts: 0, ..VARIED },
            _ => NOTHING,
        }
    });
    for (is_damaged, state) in [(false, State::Complete), (true, State::Incomplete)] {
        let mut sim = simulate(info.clone(), &[Look::Volume], limits(40), content.clone());
        sim.broken = is_damaged.then_some(|key| key.level == 0 && key.coord == [4; 3]);
        sim.set(|view| view.time = 4);
        sim.turn_until(|sim| {
            let finest = sim.places.values().filter(|(_, key)| (key.time, key.level) == (4, 0));
            finest.count() > 50
        });
        sim.set(|view| view.time = 5);
        sim.turn();
        sim.set(|view| view.time = 4);
        sim.rush(|_| {});
        assert_eq!(sim.volume(), (state, 0));
    }
}

#[test]
fn a_finer_level_gives_way_to_everything_that_somebody_waits_for() {
    let looks = [Look::Z, Look::Volume];
    let mut sim = simulate(cube(1), &looks, memory(), content(is_wall, is_wall));
    for z in [900, 100, 700] {
        sim.turn_until(|sim| sim.last.start.iter().any(is_finest));
        sim.plan();
        let finer: Vec<_> = sim.open.iter().filter(|job| is_finest(job)).collect();
        assert!(!finer.is_empty() && finer.iter().all(|job| job.rank == 3));
        sim.scrub(z);
        sim.plan();
        while sim.missing(0) > 0 {
            assert!(!sim.open.iter().any(is_finest), "it uses the line that the slice needs");
            sim.arrive(0);
            sim.plan();
        }
    }
    sim.rush(|_| {});
    assert_eq!(sim.volume(), (State::Complete, 0));
}

#[test]
fn a_damaged_slice_holds_up_no_finer_level() {
    let looks = [Look::Z, Look::Volume];
    let mut sim = simulate(cube(1), &looks, memory(), content(is_wall, is_wall));
    // There are no more than 16 layers of cubes.
    sim.broken = Some(|key| key.coord[2] > 15);
    sim.rush(|_| {});
    assert_eq!((sim.report(0).state, sim.volume()), (State::Incomplete, (State::Complete, 0)));
}

/// Seen from the front, these are all bricks along z.
#[test]
fn a_finer_level_begins_in_the_middle_of_the_picture() {
    let content = content(|_| false, |_| false);
    let mut sim = simulate(cube(1), &[Look::Volume], memory(), content);
    sim.planner.gesture(0, Gesture::Look { from: Viewpoint::Front });
    let asked = sim.rush(|_| {});
    let finest = asked.iter().filter(|request| request.key.level == 0);
    let mut first = finest.skip(32).take(4 * 16).map(|request| request.key.coord);
    assert!(first.all(|[x, y, _]| (6..10).contains(&x) && (6..10).contains(&y)));
}

/// Nobody can say which bricks vary below one that is so much coarser.
#[test]
fn a_dense_volume_with_steps_of_four_costs_a_sample() {
    let factors = [UVec3::ONE, UVec3::splat(4), UVec3::splat(16)];
    let info = source(UVec3::splat(1024), &factors);
    let mut sim = simulate(info, &[Look::Volume], memory(), Rc::new(|_| VARIED));
    let asked = sim.rush(|_| {});
    assert_eq!((sim.volume(), of_level(&asked, 0)), ((State::Complete, 1), 32));
}

/// Also if it does so in the last channel only.
#[test]
fn what_varies_for_sure_comes_right_after_the_sample() {
    let varies = |key: &BrickKey| is_wall(key) && key.channel == 1;
    let info = in_channels(cube(1), 2);
    let mut sim = simulate(info, &[Look::Volume], limits(576), content(varies, varies));
    let asked = sim.rush(|_| {});
    let finest = asked.iter().filter(|request| request.key.level == 0);
    let is_full = finest.map(|request| is_wall(&BrickKey { coord: request.key.coord, ..KEY }));
    let is_full: Vec<_> = is_full.skip(32 * 2).collect();
    let first = is_full.iter().take_while(|is_full| **is_full).count();
    assert!(first > 200 && !is_full[first..].contains(&true));
}

/// What a channel shows from afar is no news in a sample that another one needs.
#[test]
fn what_varies_for_sure_does_not_count_twice() {
    let varies = |key: &BrickKey| {
        key.channel == 1 && UVec3::from(key.coord).cmplt(UVec3::new(8, 8, 6)).all()
    };
    let info = in_channels(cube(1), 2);
    let mut sim = simulate(info, &[Look::Volume], limits(576), content(varies, varies));
    sim.rush(|_| {});
    assert_eq!(sim.volume(), (State::Complete, 0));
}

/// Half of this volume varies for sure, and a fifth of the rest, which no coarser level shows.
#[test]
fn only_what_nobody_knows_is_guessed() {
    let is_seen = |key: &BrickKey| key.coord[2] < 4;
    let varies = move |key: &BrickKey| is_seen(key) || key.coord.iter().sum::<u32>() % 5 == 0;
    let info = source(UVec3::splat(512), &ROUND);
    let mut sim = simulate(info, &[Look::Volume], limits(240), content(varies, is_seen));
    sim.rush(|_| {});
    assert_eq!(sim.volume(), (State::Complete, 0));
}

/// Each of them counts all that it needs.
#[test]
fn volumes_beside_each_other_share_the_memory() {
    let mut sim = simulate(cube(1), &[Look::Volume; 2], memory(), content(is_wall, is_wall));
    sim.rush(|_| {});
    assert_eq!(sim.volume(), (State::Complete, 1));
}

/// What was shown before says nothing about another file, or another viewport.
#[test]
fn another_picture_begins_with_a_level_that_fits() {
    let varies = |key: &BrickKey| is_wall(key) || key.time > 0;
    for is_file in [true, false] {
        let mut sim = simulate(cube(2), &[Look::Volume], memory(), content(varies, varies));
        sim.rush(|_| {});
        assert_eq!(sim.volume(), (State::Complete, 0));
        if is_file {
            sim.planner.open(cube(2)).unwrap();
        } else {
            let mut stage = sim.planner.stage().clone();
            stage.viewports[0].id = 7;
            sim.planner.set_stage(stage);
        }
        sim.set(|view| (view.time, view.volume.detail) = (1, Detail::Full));
        sim.rush(|sim| assert_eq!(sim.volume().1, 1));
    }
}

/// Nothing would stand in for the rest while the finer level loads.
#[test]
fn a_volume_of_which_only_the_middle_fits_gets_no_finer() {
    let info = source(UVec3::splat(1024), &[UVec3::ONE, UVec3::new(2, 2, 1)]);
    let content = content(|_| false, |_| false);
    let mut sim = simulate(info, &[Look::Volume], memory(), content);
    sim.rush(|_| {});
    assert_eq!(sim.volume(), (State::Incomplete, 1));
}

/// The bricks of a level at a time point that were asked for.
fn bricks_of_level(info: &SourceInfo, asked: &[BlockRequest], time: u32, level: u32) -> usize {
    let grid = |request: &BlockRequest| {
        request.brick.grid(info.levels[request.key.level as usize].geometry.size)
    };
    let channels = u32::try_from(info.channels.len()).unwrap();
    let is_it = |request: &&BlockRequest| (request.key.time, request.key.level) == (time, level);
    let asked = asked.iter().filter(is_it);
    asked
        .map(|request| {
            request.shape.bricks_of(request.key, grid(request), channels, info.times).count()
        })
        .sum()
}

proptest! {
    /// Whatever is in the bricks, and wherever somebody goes in time, also before all is there: a
    /// level that is given up is not tried again, all of the last one arrives, and nobody loads
    /// more than eight times the memory for it.
    #[test]
    fn never_more_than_eight_times_the_memory(
        grid in (3_u32..10, 3_u32..10, 3_u32..10), depth in 2_usize..5, edge in 0_usize..3,
        channels in 1_usize..4, pages in 2_u64..17,
        (varied, seen, end) in (0_u64..50, 0_u64..101, 0_u32..4), seed: u64,
        way in prop::collection::vec((0_u32..4, prop::option::of(0_usize..60)), 1..7),
        is_damaged: bool,
    ) {
        let mut info = in_channels(source(UVec3::from(grid) * 64, &ROUND[..depth]), channels);
        info.times = 4;
        for level in &mut info.levels {
            let edge = [32, 64, 128][edge];
            level.chunk = ChunkShape { x: edge, y: edge, z: edge, c: 1, t: 1 };
        }
        let chance = move |key: &BrickKey, salt: u64| {
            hash((key.coord, key.channel, key.time, salt)) % 100
        };
        let varies = move |key: &BrickKey| {
            UVec3::from(key.coord).cmplt(UVec3::from(grid)).all()
                && (key.coord[0] < end || chance(key, seed) < varied << (key.time % 2))
        };
        let is_seen = move |key: &BrickKey| varies(key) && chance(key, !seed) < seen;
        let content = content(varies, is_seen);
        let mut sim = simulate(info.clone(), &[Look::Volume], limits(pages * 8), content);
        sim.broken = is_damaged.then_some(|key| hash((key.coord, key.level)) % 40 == 0);
        for (time, turns) in way {
            sim.set(|view| view.time = time);
            if let Some(turns) = turns {
                (0..turns).for_each(|_| sim.turn());
                continue;
            }
            let mut levels = Vec::new();
            let asked = sim.rush(|sim| levels.push(sim.volume().1));
            levels.dedup();
            let is_coarser = levels.windows(2).map(|pair| pair[1] > pair[0]);
            prop_assert!(is_coarser.is_sorted(), "{levels:?}");
            let (state, level) = sim.volume();
            let mut channels = sim.report(0).channels.iter();
            // Not even the coarsest level may fit.
            let fits = channels.all(|channel| channel.left_out == 0);
            prop_assert!(fits || level as usize == depth - 1);
            let failed = sim.report(0).channels.iter().any(|channel| channel.failed > 0);
            let expected = if failed || !fits { State::Incomplete } else { State::Complete };
            prop_assert_eq!(state, expected);
            for level in 0..4 {
                let count = bricks_of_level(&info, &asked, time, level);
                prop_assert!(count as u64 <= 8 * 16 * pages, "{count} of {level}: {levels:?}");
            }
        }
    }
}
