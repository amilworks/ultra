//! Runs the planner against a simulated server and GPU.
//!
//! The simulation remembers which brick was copied to which place. After every plan it
//! checks what must never go wrong: a page entry names a place that holds exactly the brick the
//! entry is for, nobody waits for something that is not coming, every viewport shows the channels
//! that it has, and a colour picture has all its colours in a place or none.

mod lost;
mod on_screen;
mod playing;
mod saving;
mod sparse;

use std::{
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

use lens_core::{
    Axis, BrickShape, ChannelInfo, Semantics, ValueScale, VoxelType, Window,
    camera::{PlaneCamera, Viewpoint, VolumeCamera},
    color::Rgb,
    glam::{DVec2, DVec3},
    source::ChunkShape,
    view::{Camera, ChannelView, Detail, Gesture, Look, Projection, Slab, VolumeMode},
};
use proptest::prelude::*;

use super::*;
use crate::{
    frame::{Page, PageEntry, Pass, PassKind},
    report::{ChannelReport, State, ViewportReport},
    testing::{ROUND, computed, limits, look_at, source, stage, with_flat_chunks},
};

/// 512 × 384 × 48, four levels, stored plane by plane.
fn stack(channels: usize, times: u32) -> SourceInfo {
    let factors = [UVec3::ONE, UVec3::new(2, 2, 1), UVec3::new(4, 4, 2), UVec3::new(8, 8, 4)];
    let mut info = source(UVec3::new(512, 384, 48), &factors);
    for level in &mut info.levels {
        level.chunk = ChunkShape { x: 256, y: 256, z: 1, c: 1, t: 1 };
    }
    info.space = lens_core::Space::from_spacing(DVec3::new(1.0, 1.0, 2.0), None);
    info.channels = vec![ChannelInfo::default(); channels];
    info.times = times;
    info
}

struct Simulation {
    planner: Planner,
    now: f64,
    open: Vec<Job>,
    /// When each request was made.
    asked_at: BTreeMap<JobId, f64>,
    /// What is in GPU memory.
    places: BTreeMap<[u32; 3], BrickId>,
    last: Plan,
    /// Which bricks the server cannot send,
    broken: Option<fn(&BrickKey) -> bool>,
    /// and why.
    failure: Failure,
    /// Every brick has different samples.
    dense: bool,
    /// The file has no data anywhere.
    vacant: bool,
    /// What is in the bricks, if a test says so.
    content: Option<Content>,
}

type Content = Rc<dyn Fn(&BrickKey) -> BrickStats>;

/// Red alone, or sharp red over coarse green and blue, would be colours that the file does not
/// have. So each place has all three or none.
fn check_colors(pass: &Pass) {
    assert!([0, 3].contains(&pass.channels.len()), "{:?}", pass.channels);
    for window in &pass.windows {
        let size = window.stride() as usize;
        let colors = pass.pages[window.first as usize..].chunks(size).take(pass.channels.len());
        let filled: Vec<Vec<bool>> = colors
            .map(|pages| pages.iter().map(|entry| entry.page() != Page::Unmapped).collect())
            .collect();
        assert!(filled.iter().all(|color| *color == filled[0]), "{filled:?}");
    }
}

impl Simulation {
    fn new(info: SourceInfo, looks: &[Look], limits: Limits) -> Self {
        let (view, stage) = look_at(&info, looks);
        let mut planner = Planner::new(limits);
        planner.open(info).unwrap();
        planner.set_stage(stage);
        planner.set_view(&view);
        Self {
            planner,
            now: 0.0,
            open: Vec::new(),
            asked_at: BTreeMap::new(),
            places: BTreeMap::new(),
            last: Plan::default(),
            broken: None,
            failure: Failure::Damaged,
            dense: false,
            vacant: false,
            content: None,
        }
    }

    /// Some bricks are empty, some constant, most are neither.
    fn stats(&self, key: &BrickKey) -> BrickStats {
        let [x, y, z] = key.coord;
        let range = Some((0.0, 90.0));
        let varied = BrickStats { range, has_missing: false, absent: false, parts: 255 };
        let nothing = BrickStats { range: None, has_missing: true, absent: true, parts: 0 };
        if let Some(content) = &self.content {
            return content(key);
        }
        match (x * 7 + y * 5 + z * 3 + key.channel + key.time) % 11 {
            _ if self.vacant => nothing,
            _ if self.dense => varied,
            0 => BrickStats { range: Some((0.0, 0.0)), parts: 0, ..varied },
            1 => nothing,
            _ => varied,
        }
    }

    fn plan(&mut self) {
        self.now += 16.0;
        let plan = self.planner.plan(self.now);
        if plan.atlas.is_some() {
            self.places.clear();
        }
        for id in &plan.cancel {
            let before = self.open.len();
            self.open.retain(|job| job.id != *id);
            assert_eq!(self.open.len(), before - 1, "cancelled a request that is not open");
        }
        self.open.extend(&plan.start);
        self.asked_at.extend(plan.start.iter().map(|job| (job.id, self.now)));
        self.check(&plan);
        let channels = || plan.report.viewports.iter().flat_map(|viewport| &viewport.channels);
        let is_coming = !self.open.is_empty() || plan.wake.is_some();
        assert!(is_coming || channels().all(|channel| channel.pending == 0), "{:?}", plan.report);
        self.last = plan;
    }

    fn check(&self, plan: &Plan) {
        let Some(spec) = self.planner.atlas.as_ref().map(|atlas| *atlas.spec()) else { return };
        for pass in &plan.frame.passes {
            // A pass may leave out channels. Which ones it has is known from what they hold.
            let mut numbers = vec![None; pass.channels.len()];
            for (i, window) in pass.windows.iter().enumerate() {
                let grid = pass.brick.grid(window.size);
                assert!(
                    (window.min + window.dims).cmple(grid).all(),
                    "window {i} leaves the level"
                );
                for (c, number) in (0_u32..).zip(&mut numbers) {
                    for z in 0..window.dims.z {
                        for y in 0..window.dims.y {
                            for x in 0..window.dims.x {
                                let coord = window.min + UVec3::new(x, y, z);
                                let at = window.index(c, coord).unwrap();
                                let Page::Resident(origin) = pass.pages[at as usize].page() else {
                                    continue;
                                };
                                let end = origin + pass.brick.stored_size();
                                assert!(end.cmple(spec.texture_size()).all());
                                let held = self.places.get(&origin.to_array()).unwrap();
                                let key = BrickKey {
                                    time: plan.report.shown.time,
                                    channel: *number.get_or_insert(held.1.channel),
                                    level: window.level,
                                    coord: coord.to_array(),
                                };
                                assert_eq!(*held, (pass.brick, key));
                            }
                        }
                    }
                }
            }
            let covered: usize =
                pass.windows.iter().map(|w| w.stride() as usize * pass.channels.len()).sum();
            assert_eq!(covered, pass.pages.len());
            let mut shown = plan.report.channels.iter();
            for number in numbers.iter().flatten() {
                assert!(shown.any(|channel| channel == number), "{numbers:?} in another order");
            }
            if self.planner.source().unwrap().semantics == Semantics::Rgb {
                check_colors(pass);
            }
        }
        let view = self.planner.view().unwrap();
        if plan.report.shown == Moment::of(self.planner.source().unwrap(), view) {
            for (pass, report) in plan.frame.passes.iter().zip(&plan.report.viewports) {
                let channels = view.channels.iter().zip(&report.channels);
                let count = channels.filter(|(c, there)| c.window.is_some() && there.covered);
                assert!(pass.channels.len() >= count.count(), "one is hidden: {report:?}");
            }
        }
    }

    fn arrive(&mut self, index: usize) {
        if self.open.is_empty() {
            return;
        }
        let job = self.open.remove(index % self.open.len());
        let source = self.planner.source().unwrap();
        let level = source.levels[job.request.key.level as usize].geometry.size;
        let bricks: Vec<_> = job
            .request
            .shape
            .bricks_of(
                job.request.key,
                job.request.brick.grid(level),
                u32::try_from(source.channels.len()).unwrap(),
                source.times,
            )
            .map(|key| (key, self.stats(&key)))
            .collect();
        assert!(!bricks.is_empty(), "asked for a block outside the data: {job:?}");
        if self.broken.is_some_and(|is_broken| bricks.iter().any(|(key, _)| is_broken(key))) {
            self.planner.failed(job.id, self.failure, self.now);
            return;
        }
        let places = self.planner.arrived(&job, &bricks, self.now);
        for ((key, _), origin) in bricks.iter().zip(places) {
            let Some(origin) = origin else { continue };
            // Whatever overlaps is gone.
            let end = origin + job.request.brick.stored_size();
            self.places.retain(|other, (brick, _)| {
                let other = UVec3::from_array(*other);
                (other + brick.stored_size()).cmple(origin).any() || other.cmpge(end).any()
            });
            self.places.insert(origin.to_array(), (job.request.brick, *key));
        }
    }

    /// Lets some of what is asked for arrive, one after the other.
    fn send(&mut self, is_sent: impl Fn(&Job) -> bool) {
        self.plan();
        while let Some(place) = self.open.iter().position(&is_sent) {
            self.arrive(place);
            self.plan();
        }
    }

    /// Lets everything arrive. Returns the number of blocks.
    fn settle(&mut self) -> usize {
        let mut arrived = 0;
        for _ in 0..20_000 {
            self.plan();
            if self.open.is_empty() && self.last.wake.is_none() {
                return arrived;
            }
            if !self.open.is_empty() {
                self.arrive(0);
                arrived += 1;
            }
        }
        panic!("never settles: {:?}", self.last.report);
    }

    /// One refresh after the other for a while, each of them looked at, with a server that takes
    /// its time.
    fn watch(&mut self, ms: f64, answer_ms: impl Fn(&Job) -> f64, mut look: impl FnMut(&Self)) {
        let end = self.now + ms;
        while self.now < end {
            self.plan();
            look(self);
            loop {
                let is_answered = |job: &Job| self.asked_at[&job.id] + answer_ms(job) <= self.now;
                let Some(place) = self.open.iter().position(is_answered) else { break };
                self.arrive(place);
            }
        }
    }

    fn set(&mut self, change: impl FnOnce(&mut View)) {
        let mut view = self.planner.view().unwrap().clone();
        change(&mut view);
        self.planner.set_view(&view);
    }

    fn scrub(&mut self, z: i32) {
        self.set(|view| view.focus.z = f64::from(z));
    }

    /// Goes to a slice some time after the last step. Everything arrives before the next one.
    fn step(&mut self, z: i32, ms: f64) {
        self.now += ms;
        self.scrub(z);
        for _ in 0..20 {
            self.now -= 16.0;
            self.plan();
            while !self.open.is_empty() {
                self.arrive(0);
            }
        }
    }

    fn report(&self, viewport: usize) -> &ViewportReport {
        &self.last.report.viewports[viewport]
    }

    /// Bricks of the wanted level that are not there.
    fn missing(&self, viewport: usize) -> u32 {
        let channels = &self.report(viewport).channels;
        channels.iter().map(|c| c.pending + c.failed + c.left_out).sum()
    }

    fn shown(&self) -> i32 {
        self.last.report.shown.slices.z
    }
}

#[test]
fn a_slice_arrives_coarse_first_and_ends_complete() {
    let mut sim = Simulation::new(stack(2, 1), &[Look::Z], limits(256));
    sim.plan();
    let first = sim.last.start[0].request;
    assert_eq!((first.brick, first.key.level), (BrickShape::planar(Axis::Z), 3));
    assert_eq!(sim.report(0).state, State::Loading);
    sim.settle();
    let report = sim.report(0);
    assert_eq!((report.state, report.detail.level), (State::Complete, 0), "1.3 samples per pixel");
    assert!(!report.detail.limited);
    let pass = &sim.last.frame.passes[0];
    assert_eq!(pass.windows.len(), 1, "a complete pass reads one level");
    assert!(pass.pages.iter().all(|entry| entry.page() != Page::Unmapped));
}

/// Also if that is a sharp slice, because it costs less than a coarse one, and the others begin
/// with coarse ones.
#[test]
fn the_viewport_with_the_least_to_load_comes_first() {
    let mut info = source(UVec3::new(512, 512, 200), &ROUND[..3]);
    info.levels[0].chunk = ChunkShape { x: 512, y: 512, z: 1, c: 1, t: 1 };
    info.channels = vec![ChannelInfo::default(); 2];
    let looks = [Look::Volume, Look::X, Look::Y, Look::Z];
    let mut sim = Simulation::new(info, &looks, limits(512));
    sim.plan();
    let start = sim.last.start.iter().map(|job| (job.request.brick, job.request.key));
    let start: Vec<_> = start.map(|(brick, key)| (brick, key.level, key.channel)).collect();
    let slice = BrickShape::planar(Axis::Z);
    assert_eq!(start[..2], [(slice, 0, 0), (slice, 0, 1)], "{start:?}");
}

/// A flat volume that is shown coarser needs less than one of its images. A slice along another
/// axis is cut from all of them, which takes long, and no image waits for that.
#[test]
fn a_slice_comes_before_a_volume_that_has_less_to_load() {
    let mut info = source(UVec3::new(512, 512, 6), &ROUND[..3]);
    info.levels[0].chunk = ChunkShape { x: 512, y: 512, z: 1, c: 1, t: 1 };
    info.voxel = VoxelType::F32;
    let limits = Limits { loading: LoadLimits { jobs: 24, bytes: 4 << 20 }, ..limits(256) };
    let mut sim = Simulation::new(info, &[Look::Volume, Look::Y, Look::Z], limits);
    let is_short = |job: &Job| job.rank < 2;
    sim.send(is_short);
    assert!(!sim.open.is_empty(), "the other slice takes longer");
    sim.now += 1000.0;
    sim.scrub(5);
    sim.send(is_short);
    assert_eq!(sim.report(2).state, State::Complete);
}

/// Whoever has gone to a slice and stays there gets all of it before the picture beside it shows
/// anything. If that would keep the picture waiting for long, they share the line.
#[test]
fn a_slice_that_somebody_stays_at_comes_before_pictures_that_show_nothing() {
    for (edge, channels, tiles) in [(1024, 1, 16), (1024, 3, 48), (4096, 1, 0)] {
        let mut info = source(UVec3::new(edge, edge, 40), &[UVec3::ONE, UVec3::new(16, 16, 1)]);
        info.channels = vec![ChannelInfo::default(); channels];
        for level in &mut info.levels {
            level.chunk = ChunkShape { x: 256, y: 256, z: 1, c: 1, t: 1 };
        }
        let loading = LoadLimits { jobs: 64, bytes: 64 << 20 };
        let limits = Limits { loading, ..limits(256) };
        let mut sim = Simulation::new(info, &[Look::Z, Look::X], limits);
        sim.plan();
        sim.scrub(30);
        sim.plan();
        let gone_at = sim.now;
        // Its details that are on their way.
        let coming = |sim: &Simulation| {
            let keys = sim.open.iter().map(|job| job.request.key);
            keys.filter(|key| key.level == 0 && key.coord[2] == 30).count()
        };
        sim.now += 300.0;
        sim.plan();
        assert_eq!(coming(&sim), 0, "first something for the other viewport");
        assert_eq!(sim.last.wake, Some(gone_at + 500.0), "nobody else would look again then");
        sim.now = gone_at + 500.0 - 16.0;
        sim.plan();
        assert_eq!(sim.report(1).state, State::Loading);
        assert_eq!(coming(&sim), tiles, "of {channels} x {edge} x {edge} samples");
    }
}

/// A level in between makes it a little better until then. In thick chunks it is there no sooner
/// than the slice itself.
#[test]
fn a_slice_that_somebody_stays_at_does_not_wait_for_a_level_that_costs_more() {
    for (depth, order) in [(1, &[2, 0][..]), (24, &[0])] {
        let mut info = stack(1, 1);
        info.levels[2].chunk.z = depth;
        let loading = LoadLimits { jobs: 24, bytes: 64 << 20 };
        let mut sim = Simulation::new(info, &[Look::Z], Limits { loading, ..limits(256) });
        sim.plan();
        sim.scrub(30);
        sim.plan();
        sim.now += 500.0;
        sim.plan();
        let mut levels: Vec<_> = sim.last.start.iter().map(|job| job.request.key.level).collect();
        levels.dedup();
        assert_eq!(levels, order, "{depth} images in a chunk");
    }
}

#[test]
fn a_settled_view_stays_as_it_is() {
    let mut sim = Simulation::new(stack(1, 4), &[Look::Z, Look::Volume], limits(256));
    sim.settle();
    let before = sim.last.clone();
    for _ in 0..5 {
        sim.plan();
        assert_eq!(sim.last, before);
    }
}

#[test]
fn the_next_slices_are_already_there() {
    let mut sim = Simulation::new(stack(1, 1), &[Look::Z], limits(256));
    sim.settle();
    for z in 25..27 {
        sim.scrub(z);
        sim.plan();
        assert_eq!((sim.report(0).state, sim.shown()), (State::Complete, z));
    }
    sim.settle();
    for z in 27..33 {
        sim.scrub(z);
        sim.plan();
        assert_eq!((sim.report(0).state, sim.shown()), (State::Complete, z), "now six ahead");
    }
    // Before anything has moved, both neighbours are likely.
    let mut sim = Simulation::new(stack(1, 1), &[Look::Z], limits(256));
    sim.settle();
    sim.scrub(23);
    sim.plan();
    assert_eq!((sim.report(0).state, sim.shown()), (State::Complete, 23));
}

#[test]
fn somebody_fast_is_looked_ahead_of_further() {
    // One slice with every refresh, or one from time to time.
    for (ms, there, missing) in [(16.0, 31, 32), (300.0, 26, 27)] {
        let mut sim = Simulation::new(stack(1, 1), &[Look::Z], limits(256));
        sim.scrub(0);
        sim.settle();
        (1..=20).for_each(|z| sim.step(z, ms));
        let mut is_there = |z: i32| {
            sim.scrub(z);
            sim.plan();
            sim.report(0).state == State::Complete
        };
        assert!(is_there(there) && !is_there(missing), "a step in {ms} ms");
    }
}

#[test]
fn nobody_is_looked_ahead_of_endlessly() {
    let mut info = source(UVec3::new(64, 64, 900), &[UVec3::ONE]);
    info.levels[0].chunk = ChunkShape { x: 64, y: 64, z: 1, c: 1, t: 1 };
    let mut sim = Simulation::new(info, &[Look::Z], limits(256));
    (0..=600).step_by(10).for_each(|z| sim.step(z, 16.0));
    let atlas = sim.planner.atlas.as_ref().unwrap();
    let is_there = |z: &u32| {
        let key = BrickKey { time: 0, channel: 0, level: 0, coord: [0, 0, *z] };
        atlas.get(&(BrickShape::planar(Axis::Z), key)).is_some()
    };
    assert_eq!((0..900).rev().find(is_there), Some(632), "32 slices from the present one");
}

#[test]
fn turning_round_looks_ahead_in_the_other_direction() {
    let mut sim = Simulation::new(stack(1, 1), &[Look::Z], limits(256));
    sim.settle();
    sim.scrub(32);
    sim.settle();
    sim.scrub(31);
    sim.plan();
    assert_eq!((sim.report(0).state, sim.shown()), (State::Complete, 31), "one step back");
    sim.settle();
    sim.scrub(25);
    sim.plan();
    assert_eq!((sim.report(0).state, sim.shown()), (State::Complete, 25));
}

#[test]
fn a_slice_that_has_to_load_does_not_leave_a_hole() {
    let mut sim = Simulation::new(stack(1, 1), &[Look::Z], limits(256));
    sim.settle();
    sim.scrub(2);
    sim.plan();
    assert_eq!(sim.shown(), 24, "the old slice stays for a moment");
    assert!(sim.last.wake.is_some());
    assert_eq!(sim.report(0).state, State::Loading, "but the report is about the new one");
    sim.now += 250.0;
    sim.plan();
    assert_eq!(sim.shown(), 2, "not for longer");
    sim.settle();
    assert_eq!((sim.shown(), sim.report(0).state), (2, State::Complete));
}

#[test]
fn scrubbing_faster_than_the_line_shows_what_has_arrived() {
    let mut info = stack(1, 1);
    info.levels.truncate(1);
    let mut sim = Simulation::new(info, &[Look::Z], limits(256));
    sim.dense = true;
    sim.scrub(0);
    sim.settle();
    let mut seen = Vec::new();
    for z in 1..48 {
        // Two blocks arrive per step. A slice has four, and the next ones are loaded too.
        sim.scrub(z);
        for _ in 0..2 {
            sim.plan();
            sim.arrive(0);
        }
        sim.plan();
        seen.push(sim.shown());
    }
    assert!(seen.is_sorted(), "never back: {seen:?}");
    assert!(seen.last() >= Some(&42), "six requests are on their way: {seen:?}");
    seen.dedup();
    assert!(seen.len() >= 20, "every second one, since a slice takes two steps: {seen:?}");
}

#[test]
fn a_channel_appears_as_soon_as_it_has_something_to_show() {
    let mut sim = Simulation::new(stack(3, 1), &[Look::Z], limits(256));
    sim.settle();
    sim.set(|view| view.channels.truncate(2));
    sim.scrub(4);
    sim.plan();
    sim.now += 300.0;
    sim.plan();
    assert_eq!(sim.last.report.channels, [0, 1], "nothing is there: both have holes");
    sim.settle();
    let (view, _) = look_at(sim.planner.source().unwrap(), &[Look::Z]);
    sim.planner.set_view(&View { focus: DVec3::new(0.0, 0.0, 4.0), ..view });
    sim.plan();
    assert_eq!(sim.last.report.channels, [0, 1], "the third has not arrived");
    sim.settle();
    assert_eq!(sim.last.report.channels, [0, 1, 2]);
}

/// Each colour is in chunks of its own, and red arrives first.
#[test]
fn the_channels_of_a_colour_picture_appear_together() {
    let mut info = stack(3, 1);
    info.semantics = Semantics::Rgb;
    let mut sim = Simulation::new(info, &[Look::Z], limits(256));
    let answer_ms = |job: &Job| 200.0 + 100.0 * f64::from(job.request.key.channel);
    let mut filled = |z: i32, broken: Option<fn(&BrickKey) -> bool>| {
        sim.broken = broken;
        sim.scrub(z);
        // With every refresh, the simulation checks that no place has some of the colours only.
        sim.watch(3000.0, answer_ms, |_| ());
        let pass = &sim.last.frame.passes[0];
        let filled = pass.pages.iter().filter(|entry| entry.page() != Page::Unmapped).count();
        (pass.channels.len(), filled > 0, filled == pass.pages.len())
    };
    assert_eq!(filled(24, None), (3, true, true));
    let blue = filled(40, Some(|key| key.channel == 2 && key.level < 2));
    assert_eq!(blue, (3, true, false), "all three are coarser");
    let red = filled(4, Some(|key| key.channel == 0));
    assert_eq!(red, (3, false, false), "an empty place, and no picture without red");
}

#[test]
fn a_volume_takes_the_finest_level_that_fits() {
    let settle = |mib| {
        let mut sim = Simulation::new(stack(1, 1), &[Look::Volume], limits(mib));
        sim.dense = true;
        sim.set(|view| view.volume.detail = Detail::Full);
        sim.settle();
        assert_eq!(sim.report(0).state, State::Complete);
        (sim.report(0).detail.level, sim.report(0).detail.limited)
    };
    // 8 × 6 cubes of 512 KiB, and the coarser levels.
    assert_eq!(settle(64), (0, false));
    assert_eq!(settle(24), (1, true));
}

#[test]
fn slices_of_large_data_are_as_sharp_as_the_screen() {
    // With a volume next to them, on every kind of machine.
    let looks = [Look::Z, Look::Y, Look::X, Look::Volume];
    for (size, channels, factor) in [
        ([2048, 2048, 2048], 4, 4.0),
        ([1024, 1024, 1024], 1, 1.0),
        ([1024, 1024, 300], 2, 1.0),
        ([1024, 1024, 200], 3, 1.0),
        ([2048, 2048, 500], 1, 1.0),
        ([1024, 1024, 60], 8, 1.0),
    ] {
        let mut info = source(size.into(), &ROUND);
        let shown = ChannelInfo { active: Some(true), ..ChannelInfo::default() };
        info.channels = vec![shown; channels];
        for mib in [160, 256, 384, 512, 1024] {
            let mut sim = Simulation::new(info.clone(), &looks, limits(mib));
            let stage = sim.planner.stage().clone();
            sim.planner.set_stage(Stage { size: stage.size * 3, pixel_ratio: 3.0, ..stage });
            for id in 0..3 {
                sim.planner.gesture(id, Gesture::Zoom { factor, x: 200.0, y: 150.0 });
            }
            sim.plan();
            for id in 0..3 {
                let detail = sim.report(id).detail;
                let seen = (detail.level, detail.limited);
                assert_eq!(seen, (0, false), "{size:?}, {mib} MiB, viewport {id}");
            }
        }
    }
}

#[test]
fn what_fits_into_memory_is_shown_whole_in_every_viewport() {
    let looks = [Look::Z, Look::X, Look::Y, Look::Volume];
    for (size, channels, slab, mib) in [
        ([64, 64, 36], 1, 1, 512),
        ([96, 96, 60], 1, 1, 512),
        ([128, 128, 60], 1, 1, 512),
        ([160, 160, 160], 2, 1, 512),
        ([256, 256, 176], 1, 5, 512),
        // It needs 37 pages, and no texture has just as many.
        ([256, 64, 1856], 1, 1856, 512),
        // There is not enough for every slice across z, but nobody sees more than one.
        ([512, 512, 100], 2, 1, 160),
    ] {
        let mut info = source(size.into(), &[UVec3::ONE]);
        info.channels = vec![ChannelInfo::default(); channels];
        let mut sim = Simulation::new(info, &looks, limits(mib));
        sim.dense = true;
        sim.set(|view| {
            view.slab = Slab::of(slab, Projection::Maximum);
            view.volume.detail = Detail::Full;
        });
        sim.settle();
        for report in &sim.last.report.viewports {
            let seen = (report.state, report.detail.limited);
            assert_eq!(seen, (State::Complete, false), "{size:?}: {report:?}");
        }
    }
}

#[test]
fn what_cannot_load_is_reported_and_the_rest_arrives() {
    let mut sim = Simulation::new(stack(1, 1), &[Look::Z], limits(256));
    sim.planner.gesture(0, Gesture::Zoom { factor: 1.5, x: 200.0, y: 150.0 });
    sim.broken = Some(|key| key.coord[0] == 1);
    sim.settle();
    let channel = sim.report(0).channels[0];
    assert!(channel.failed > 0 && channel.pending == 0, "{channel:?}");
    assert_eq!(sim.report(0).state, State::Incomplete);
    assert_eq!(sim.last.report.problem, Some(Failure::Damaged));
    sim.broken = None;
    sim.planner.retry();
    sim.settle();
    assert_eq!((sim.report(0).state, sim.last.report.problem), (State::Complete, None));
}

/// What had to wait for the end of the scrubbing. Nothing arrives then that would wake anybody.
#[test]
fn after_two_quick_steps_the_rest_is_asked_for() {
    let mut sim = Simulation::new(stack(1, 1), &[Look::Z], limits(256));
    sim.settle();
    for _ in 0..2 {
        sim.set(|view| view.focus.z += 1.0);
        sim.plan();
    }
    sim.planner.set_stage(stage(&[Look::Volume]));
    sim.settle();
    assert_eq!(sim.report(0).state, State::Complete);
}

/// Somebody comes nearer without a connection, and goes back to what is there.
#[test]
fn a_lost_connection_is_no_problem_while_nothing_is_missing() {
    let factors = [UVec3::ONE, UVec3::new(4, 4, 1), UVec3::new(16, 16, 1)];
    let info = source(UVec3::new(4096, 3072, 1), &factors);
    let mut sim = Simulation::new(info, &[Look::Z], limits(256));
    sim.settle();
    sim.planner.gesture(0, Gesture::Zoom { factor: 6.0, x: 200.0, y: 150.0 });
    for _ in 0..200 {
        sim.plan();
        for job in mem::take(&mut sim.open) {
            sim.planner.failed(job.id, Failure::Offline, sim.now);
        }
    }
    assert_eq!(sim.last.report.problem, Some(Failure::Offline));
    sim.planner.gesture(0, Gesture::Fit);
    sim.plan();
    assert_eq!((sim.report(0).state, sim.last.report.problem), (State::Complete, None));
}

/// The server reads the whole volume for the first parts that it computes. Beside them it may read
/// a little for a slice, but not a large part of the file for another one, or for the volume.
#[test]
fn what_would_hold_up_the_first_parts_waits_for_them() {
    let looks = [Look::Z, Look::Y, Look::X, Look::Volume];
    let open = |info| Simulation { dense: true, ..Simulation::new(info, &looks, limits(256)) };
    let answer_ms = |job: &Job| if job.request.key.level > 0 { 9999.0 } else { 20.0 };
    let states = |sim: &Simulation| [0, 1, 2, 3].map(|at| sim.report(at).state);

    // Stored in tiles that are wide and low. A slice across y needs a sixth of the file, and one
    // across x a half.
    let mut info = computed(UVec3::new(512, 384, 100), &[UVec3::ONE, UVec3::splat(4)]);
    info.levels[0].chunk = ChunkShape { x: 256, y: 64, z: 1, c: 1, t: 1 };
    let mut sim = open(info.clone());
    sim.watch(2000.0, answer_ms, |_| {});
    assert_eq!(states(&sim), [State::Complete, State::Complete, State::Loading, State::Loading]);
    sim.settle();
    assert_eq!(states(&sim), [State::Complete; 4]);

    // Nothing waits for what does not come at all, however much of the file it needs.
    info.levels[0].chunk = ChunkShape { x: 512, y: 384, z: 1, c: 1, t: 1 };
    let mut sim = Simulation { broken: Some(|key| key.level > 0), ..open(info) };
    sim.settle();
    assert_eq!(states(&sim), [State::Complete; 4]);

    // First parts that are stored are no work for the server. Across x is a quarter of this file.
    let mut sim = open(source(UVec3::new(256, 384, 100), &[UVec3::ONE, UVec3::splat(4)]));
    sim.watch(2000.0, answer_ms, |_| {});
    assert_eq!(states(&sim)[1..3], [State::Complete; 2]);

    // Details from a smaller level that is stored are read from there, and not from level 0.
    let mut info = computed(UVec3::new(4096, 3072, 16), &[1, 8, 32].map(UVec3::splat));
    info.levels[1].computed = false;
    let mut sim = open(info);
    sim.watch(2000.0, |job| if job.request.key.level > 1 { 9999.0 } else { 20.0 }, |_| {});
    assert_eq!(states(&sim)[0], State::Complete);
}

/// One slice of level 0 is less to load than a box with 32 of a smaller level. But whoever goes on
/// needs the next ones, too.
#[test]
fn whoever_goes_on_before_level_0_is_here_gets_boxes() {
    let flat = [1, 2, 4, 8].map(|edge| UVec3::new(edge, edge, 1));
    let info = computed(UVec3::new(1024, 1024, 128), &flat);
    let mut sim = Simulation { dense: true, ..Simulation::new(info, &[Look::Z], limits(256)) };
    let level = |sim: &Simulation| sim.report(0).detail.level;
    let half_a_second = |_: &Job| 500.0;
    let never = |_: &Job| f64::INFINITY;
    for z in [20, 100] {
        sim.scrub(z);
        sim.watch(5000.0, half_a_second, |sim| assert_eq!(level(sim), 0, "it is in time"));
        assert_eq!(sim.report(0).state, State::Complete);
    }
    for z in [90, 80, 70, 60] {
        sim.scrub(z);
        sim.watch(100.0, never, |sim| {
            assert_eq!(level(sim), u32::from(z < 90), "{z}, one step is no beat");
            let windows = &sim.last.frame.passes[0].windows;
            let seen: Vec<_> = windows.iter().map(|window| window.level).collect();
            assert_eq!((sim.shown(), seen), (100, vec![0]), "what is on screen stays sharp");
        });
    }
    // Whoever has stopped waits for no more than this slice. Nothing arrives that would tell so.
    sim.watch(200.0, never, |_| {});
    let stops_at = sim.last.wake.unwrap();
    assert!(level(&sim) == 1 && stops_at < sim.now + 50.0, "{} {:?}", sim.now, sim.last.report);
    sim.now = stops_at;
    sim.plan();
    assert_eq!(level(&sim), 0);
}

/// Whoever goes on gets boxes, which take less memory than the level 0 of whoever stays.
#[test]
fn a_volume_keeps_its_level_while_somebody_goes_through_slices() {
    let factors = [(1, 1), (2, 1), (4, 1), (8, 2)].map(|(edge, z)| UVec3::new(edge, edge, z));
    let mut info = computed(UVec3::new(1024, 1024, 128), &factors);
    info.channels = vec![ChannelInfo::default(); 3];
    let looks = [Look::Z, Look::Volume];
    let mut sim = Simulation { dense: true, ..Simulation::new(info, &looks, limits(64)) };
    let levels = |sim: &Simulation| [0, 1].map(|at| sim.report(at).detail.level);
    sim.settle();
    let before = levels(&sim);
    for z in [60, 56, 52] {
        sim.scrub(z);
        sim.watch(100.0, |_| f64::INFINITY, |sim| assert_eq!(levels(sim)[1], before[1], "at {z}"));
    }
    assert_eq!((before[0], levels(&sim)[0]), (0, 1));
}

/// They share its bricks. If it had to leave room for these, it would get coarser, and then finer
/// again, because nothing could be cut from it any more.
#[test]
fn a_volume_keeps_its_level_when_slices_are_cut_from_it() {
    let factors = [1, 2, 4].map(|edge| UVec3::new(edge, edge, 1));
    let info = with_flat_chunks(computed(UVec3::new(320, 320, 64), &factors));
    let looks = [Look::Z, Look::Y, Look::X, Look::Volume];
    let mut sim = Simulation { dense: true, ..Simulation::new(info, &looks, limits(24)) };
    sim.set(|view| view.slab = Slab::of(9, Projection::Maximum));
    sim.plan();
    let level = sim.report(3).detail.level;
    sim.settle();
    let is_cut = [1, 2].map(|at| !sim.last.frame.passes[at].brick.is_planar());
    assert_eq!((sim.report(3).detail.level, is_cut), (level, [true; 2]));
}

/// Several of its bricks lie behind each other in thick slices. There may be no room for the finest
/// ones, but for bricks of their own.
#[test]
fn slices_stay_sharp_when_the_volume_beside_them_is_there() {
    let info = with_flat_chunks(computed(UVec3::new(384, 384, 128), &ROUND));
    let looks = [Look::Y, Look::X, Look::Volume];
    let mut sim = Simulation { dense: true, ..Simulation::new(info, &looks, limits(48)) };
    sim.set(|view| view.slab = Slab::of(15, Projection::Maximum));
    sim.plan();
    let levels = |sim: &Simulation| [0, 1, 2].map(|at| sim.report(at).detail.level);
    assert_eq!(levels(&sim), [0, 0, 1]);
    sim.settle();
    assert_eq!(levels(&sim), [0, 0, 1]);
}

/// Otherwise it would wait for those that the other viewports show in between.
#[test]
fn a_slice_takes_the_turn_of_the_level_in_between_that_it_leaves_out() {
    let info = computed(UVec3::new(512, 512, 128), &ROUND);
    let mut sim = Simulation::new(info, &[Look::Y, Look::Z], limits(256));
    sim.send(|job| job.request.key.level == 3);
    let levels: Vec<_> = sim.open.iter().map(|job| job.request.key.level).collect();
    assert_eq!(levels[..5], [0, 0, 0, 0, 2], "{:?}", sim.open);
}

/// The levels of the file consist of images. A slice of one in between would need all of these.
#[test]
fn a_slice_with_chunks_of_its_own_does_not_wait_for_another_level() {
    let factors = [1, 2, 4, 8].map(|factor| UVec3::new(factor, factor, 1));
    let mut info = source(UVec3::new(1024, 1024, 300), &factors);
    for level in &mut info.levels {
        let UVec3 { x, y, .. } = level.geometry.size;
        level.chunk = ChunkShape { x, y, z: 1, c: 1, t: 1 };
    }
    for (info, expected) in [(info.clone(), &[0, 2, 3][..]), (with_flat_chunks(info), &[0, 3])] {
        let mut sim = Simulation::new(info, &[Look::Y], limits(256));
        sim.settle();
        assert_eq!((sim.report(0).state, sim.report(0).detail.level), (State::Complete, 0));
        let levels: BTreeSet<u32> = sim.places.values().map(|(_, key)| key.level).collect();
        assert!(levels.iter().eq(expected), "{levels:?}");
    }
}

/// With a volume of the same level, no other slice has to be loaded. A coarser one is of no use.
/// The report says so where the slice could have come in chunks of its own.
#[test]
fn slices_are_cut_from_a_volume_that_has_all_of_their_level() {
    let (small, large) = (UVec3::new(512, 512, 128), UVec3::new(2048, 1024, 64));
    for (size, detail, level, is_cut) in [
        (small, Detail::Full, 0, true),
        (small, Detail::Screen, 0, false),
        (large, Detail::Screen, 2, true),
    ] {
        let info = with_flat_chunks(computed(size, &ROUND));
        let mut sim = Simulation::new(info, &[Look::Y, Look::X, Look::Volume], limits(512));
        sim.dense = true;
        sim.set(|view| view.volume.detail = detail);
        sim.plan();
        let own = |sim: &Simulation| {
            let bricks = sim.open.iter().filter_map(|job| job.request.brick.normal());
            bricks.collect::<Vec<_>>()
        };
        assert!(own(&sim).contains(&Axis::X) && own(&sim).contains(&Axis::Y), "before that");
        sim.settle();
        for place in [DVec3::splat(100.0), DVec3::new(400.0, 40.0, 7.0)] {
            sim.set(|view| view.focus = place);
            sim.plan();
            assert_eq!(own(&sim).is_empty(), is_cut, "{:?}", sim.open);
            let [one, other] = [0, 1].map(|at| sim.report(at));
            assert_eq!([one.detail.level, other.detail.level], [level; 2]);
            assert_eq!([one.state, other.state] == [State::Complete; 2], is_cut, "{one:?}");
            let from_volume = [one, other].map(|it| it.plane.map(|plane| plane.from_volume));
            assert_eq!(from_volume, [Some(is_cut && level == 0); 2]);
            sim.settle();
        }
    }
}

#[test]
fn a_file_without_coarser_levels_says_that_it_does_not_fit() {
    let info = source(UVec3::new(8192, 8192, 1), &[UVec3::ONE]);
    let mut sim = Simulation::new(info, &[Look::Z], limits(64));
    sim.dense = true;
    sim.settle();
    let report = sim.report(0);
    assert_eq!(report.state, State::Incomplete);
    assert!(report.detail.limited);
    let channel = report.channels[0];
    assert_eq!((channel.wanted, channel.left_out), (1024, 1024 - 512));
    assert_eq!(channel.pending + channel.failed, 0);
    assert!(!channel.covered, "half of it is empty");
}

/// A table for so many bricks would not fit on any GPU.
#[test]
fn a_picture_that_cannot_be_shown_at_all_is_not_called_complete() {
    let info = source(UVec3::new(4_200_000, 100, 1), &[UVec3::ONE]);
    let mut sim = Simulation::new(info, &[Look::Volume], limits(64));
    sim.settle();
    let report = sim.report(0);
    assert_eq!(report.state, State::Incomplete);
    assert!(report.detail.limited && !report.channels[0].covered);
}

#[test]
fn places_without_data_in_the_file_are_counted() {
    let mut sim = Simulation::new(stack(1, 1), &[Look::Z], limits(256));
    sim.planner.gesture(0, Gesture::Zoom { factor: 1.5, x: 200.0, y: 150.0 });
    // Bricks of slice 1 are missing where 7x + 5y + 3 is 1 more than a multiple of 11.
    for (z, absent) in [(20, 0), (22, 1), (2, 1)] {
        sim.scrub(z);
        sim.settle();
        let missing = (0..2).flat_map(|x| (0..2).map(move |y| (x, y)));
        let expected =
            missing.filter(|(x, y)| (x * 7 + y * 5 + z.unsigned_abs() * 3) % 11 == 1).count();
        let channel = sim.report(0).channels[0];
        assert_eq!(channel.absent as usize, expected, "slice {z}, {absent}");
        assert_eq!(channel.gaps, expected > 0, "nothing stands in for them");
    }
}

#[test]
fn a_file_without_any_data_is_complete_in_every_viewport() {
    let looks = [Look::Z, Look::X, Look::Y, Look::Volume];
    for (size, factors) in [
        ([64, 64, 36], &ROUND[..1]),
        ([200, 160, 120], &ROUND[..1]),
        ([320, 256, 64], &ROUND[..2]),
        ([512, 512, 300], &ROUND[..]),
        ([1024, 1024, 400], &ROUND[..]),
    ] {
        for mib in [64, 160, 512] {
            let mut sim = Simulation::new(source(size.into(), factors), &looks, limits(mib));
            sim.vacant = true;
            sim.settle();
            for report in &sim.last.report.viewports {
                let channel = report.channels[0];
                let seen = (report.state, channel.left_out, channel.absent);
                assert_eq!(seen, (State::Complete, 0, channel.wanted), "{size:?}, {mib} MiB");
            }
        }
    }
}

#[test]
fn peaks_never_hide_what_a_mode_would_show() {
    let mut sim = Simulation::new(stack(1, 1), &[Look::Volume], limits(64));
    sim.set(|view| {
        view.volume.mode = VolumeMode::Composite;
        view.channels[0].invert = true;
        view.channels[0].gamma = 2.0;
    });
    sim.settle();
    let peaks = |sim: &Simulation| -> Vec<u8> {
        let pass = &sim.last.frame.passes[0];
        assert!(matches!(pass.kind, PassKind::Volume(_)));
        let resident = |entry: &&PageEntry| matches!(entry.page(), Page::Resident(_));
        pass.pages.iter().filter(resident).map(|entry| entry.peak()).collect()
    };
    assert!(!peaks(&sim).is_empty());
    assert!(peaks(&sim).iter().all(|&peak| peak == 255), "inverted: the lowest value is brightest");
    sim.set(|view| view.volume.mode = VolumeMode::Maximum);
    sim.plan();
    let places = "the rest of the tone follows a projection, so it is 90 of 100";
    assert!(peaks(&sim).iter().all(|&peak| peak == 230), "{places}");
}

#[test]
fn labels_are_drawn_as_one_channel() {
    let mut info = stack(3, 1);
    info.semantics = Semantics::Labels;
    let mut sim = Simulation::new(info, &[Look::Z], limits(64));
    sim.settle();
    let pass = &sim.last.frame.passes[0];
    assert_eq!((pass.channels.len(), pass.labels), (1, true));
}

/// A volume has none, and is not drawn again because of them.
#[test]
fn marks_change_slices_and_nothing_else() {
    for (semantics, change) in
        [(Semantics::Intensity, [true, false]), (Semantics::Labels, [false; 2])]
    {
        let mut info = stack(1, 1);
        info.semantics = semantics;
        let mut sim = Simulation::new(info, &[Look::Z, Look::Volume], limits(64));
        sim.settle();
        let before = sim.last.frame.passes.clone();
        sim.set(|view| view.channels[0].marks = true);
        sim.settle();
        let after = &sim.last.frame.passes;
        let changed: Vec<bool> = before.iter().zip(after).map(|(old, new)| old != new).collect();
        assert_eq!(changed, change, "{semantics:?}");
    }
}

/// A volume looks at interpolated values, and nothing is compared with the number of a label.
#[test]
fn samples_are_compared_first_in_slices_and_nowhere_else() {
    for (semantics, expected) in
        [(Semantics::Intensity, [true, false]), (Semantics::Labels, [false; 2])]
    {
        let mut info = stack(1, 1);
        info.semantics = semantics;
        let mut sim = Simulation::new(info, &[Look::Z, Look::Volume], limits(64));
        let mut compares = |window: Window| {
            sim.set(|view| view.channels[0].window = Some(window));
            sim.settle();
            let passes = sim.last.frame.passes.iter();
            passes.map(|pass| pass.channels[0].compares).collect::<Vec<_>>()
        };
        assert_eq!(compares(Window::new(30.5, 30.5)), expected, "{semantics:?}");
        assert_eq!(compares(Window::new(30.5, 90.5)), [false; 2], "{semantics:?}");
    }
}

#[test]
fn a_viewport_without_pixels_costs_nothing() {
    let mut sim = Simulation::new(stack(1, 1), &[Look::Z, Look::Volume], limits(64));
    let mut stage = stage(&[Look::Z, Look::Volume]);
    stage.viewports[1].width = 0.0;
    sim.planner.set_stage(stage);
    sim.settle();
    assert_eq!(sim.last.report.viewports.len(), 1);
    assert_eq!(sim.last.frame.passes.len(), 1);
}

#[test]
fn reports_say_where_a_slice_lies() {
    let mut info = stack(1, 1);
    info.space.frame = lens_core::geometry::SpaceFrame::Patient;
    let mut sim = Simulation::new(info, &[Look::Z], limits(64));
    sim.plan();
    let report = sim.report(0);
    let plane = report.plane.unwrap();
    assert_eq!(plane.slices, [24, 1]);
    assert!(plane.edges.is_some() && report.scale_bar.is_some() && report.fitted);
    let json = serde_json::to_value(report).unwrap();
    assert_eq!(json["state"], "loading");
    assert_eq!(json["detail"]["factor"][0], 1.0);
}

/// The interface knows the pointer in logical pixels of the canvas, and nothing else.
#[test]
fn a_place_on_the_canvas_is_a_place_in_the_file() {
    for pixel_ratio in [1.0, 1.5, 2.0] {
        let mut sim = Simulation::new(stack(1, 1), &[Look::Z, Look::Y], limits(64));
        let mut stage = stage(&[Look::Z, Look::Y]);
        stage.size = (DVec2::new(800.0, 340.0) * pixel_ratio).as_uvec2();
        stage.pixel_ratio = pixel_ratio;
        for viewport in &mut stage.viewports {
            viewport.y = 40.0;
        }
        sim.planner.set_stage(stage.clone());
        sim.planner.gesture(0, Gesture::Zoom { factor: 3.0, x: 100.0, y: 200.0 });
        sim.plan();
        for (viewport, report) in stage.viewports.iter().zip(&sim.last.report.viewports) {
            let plane = report.plane.unwrap();
            let Camera::Plane(camera) = report.camera else { panic!() };
            // The camera looks at the middle of the viewport.
            let middle = DVec2::new(viewport.x + 200.0, viewport.y + 150.0);
            let across = 1.0 - camera.normal.unit();
            let error = (plane.frame.at(middle) - camera.center) * across;
            assert!(error.length() < 1e-9, "{error} at {pixel_ratio}");
            // A step to the right is as long as the scale says.
            let step = (plane.frame.du * DVec3::new(1.0, 1.0, 2.0)).length();
            assert!((step - camera.scale).abs() < 1e-9);
        }
    }
}

#[test]
fn reports_say_when_there_is_something_of_a_channel_everywhere() {
    let mut sim = Simulation::new(stack(2, 1), &[Look::Z], limits(256));
    sim.plan();
    let covered = |sim: &Simulation| {
        let channels = &sim.report(0).channels;
        channels.iter().map(|channel| (channel.covered, channel.pending > 0)).collect::<Vec<_>>()
    };
    assert_eq!(covered(&sim), [(false, true); 2]);
    while !covered(&sim).contains(&(true, true)) {
        assert!(!sim.open.is_empty(), "coarser data comes before the rest");
        sim.arrive(0);
        sim.plan();
    }
    sim.settle();
    assert_eq!(covered(&sim), [(true, false); 2]);
}

#[test]
fn without_a_source_only_the_empty_viewports_are_left() {
    let mut sim = Simulation::new(stack(1, 1), &[Look::Z, Look::Volume], limits(64));
    sim.plan();
    let Frame { passes, grounds, .. } = &sim.last.frame;
    assert!(passes.iter().map(|pass| pass.rect).eq(grounds.iter().map(|ground| ground.rect)));
    assert_eq!(sim.planner.close().len(), sim.open.len());
    let empty = Frame { passes: Vec::new(), lines: Vec::new(), ..sim.last.frame.clone() };
    assert_eq!(sim.planner.plan(sim.now), Plan { frame: empty, ..Plan::default() });
}

#[test]
fn reports_name_the_smallest_and_the_largest_value_in_sight() {
    let mut info = stack(1, 1);
    // Codes from 0 to 90, and the largest code is the smallest value.
    info.channels[0].scale = ValueScale::new(-2.0, 100.0).unwrap();
    let mut sim = Simulation::new(info, &[Look::Z], limits(256));
    sim.plan();
    assert_eq!(sim.report(0).channels[0].range, None, "nothing has arrived");
    let stands_in = |sim: &Simulation| {
        let report = &sim.report(0).channels[0];
        report.covered && report.pending == report.wanted
    };
    while !stands_in(&sim) {
        sim.arrive(0);
        sim.plan();
    }
    assert_eq!(sim.report(0).channels[0].range, Some([-80.0, 100.0]), "a coarser picture");
    sim.settle();
    assert_eq!(sim.report(0).channels[0].range, Some([-80.0, 100.0]));
}

#[test]
fn reports_name_the_viewpoint_until_the_volume_is_turned() {
    let mut sim = Simulation::new(stack(1, 1), &[Look::Z, Look::Volume], limits(64));
    let mut after = |gesture| {
        sim.planner.gesture(1, gesture);
        sim.plan();
        [0, 1].map(|viewport| sim.report(viewport).from)
    };
    assert_eq!(after(Gesture::Fit), [None, Some(Viewpoint::Tilted)]);
    assert_eq!(after(Gesture::Look { from: Viewpoint::Top }), [None, Some(Viewpoint::Top)]);
    assert_eq!(after(Gesture::Orbit { dx: 1.0, dy: 0.0 }), [None, None]);
}

/// A fifth of the viewport, but not more than 160 pixels.
#[test]
fn a_scale_bar_leaves_the_picture_to_the_data() {
    for (width, longest) in [(400.0, 80.0), (2000.0, 160.0)] {
        let mut sim = Simulation::new(stack(1, 1), &[Look::Z], limits(256));
        let mut stage = stage(&[Look::Z]);
        (stage.size.x, stage.viewports[0].width) = (2000, width);
        sim.planner.set_stage(stage);
        // So long is a bar of 100 samples, or one of 50 where that is too long.
        for (pixels, bar) in [(longest, longest), (longest + 1.0, (longest + 1.0) / 2.0)] {
            let camera =
                PlaneCamera { normal: Axis::Z, center: DVec3::ZERO, scale: 100.0 / pixels };
            let place = Gesture::Place { camera: Camera::Plane(camera), fitted: false };
            sim.planner.gesture(0, place);
            sim.plan();
            let drawn = sim.report(0).scale_bar.as_ref().unwrap().pixels;
            assert!((drawn - bar).abs() < 1e-9, "{drawn} of {width}, not {bar}");
        }
    }
}

#[test]
fn a_perspective_view_has_no_scale_bar() {
    let mut sim = Simulation::new(stack(1, 1), &[Look::Volume], limits(256));
    sim.settle();
    let report = sim.report(0);
    assert!(report.scale_bar.is_some());
    let Camera::Volume(camera) = report.camera else { panic!() };
    let camera = Camera::Volume(VolumeCamera { field_of_view: Some(30.0), ..camera });
    sim.planner.gesture(0, Gesture::Place { camera, fitted: true });
    sim.plan();
    assert_eq!(sim.report(0).scale_bar, None);
}

#[test]
fn a_channel_is_loaded_but_not_drawn_before_its_window_is_known() {
    let mut sim = Simulation::new(stack(2, 1), &[Look::Z, Look::Volume], limits(256));
    let mut windows = [None, Some(Window::new(0.0, 100.0))];
    let set = |sim: &mut Simulation, windows: [Option<Window>; 2]| {
        sim.set(|view| {
            for (channel, window) in view.channels.iter_mut().zip(windows) {
                channel.window = window;
            }
        });
    };
    set(&mut sim, [None, None]);
    sim.settle();
    let drawn = |sim: &Simulation| sim.last.report.channels.clone();
    assert_eq!(drawn(&sim), [] as [u32; 0]);
    assert!(sim.last.frame.passes.iter().all(|pass| pass.channels.is_empty()));
    assert_eq!(sim.missing(0) + sim.missing(1), 0, "everything has been loaded");
    assert_eq!([sim.report(0).state, sim.report(1).state], [State::Loading; 2]);
    set(&mut sim, windows);
    sim.plan();
    assert_eq!((drawn(&sim), sim.report(0).state), (vec![1], State::Loading));
    windows[0] = Some(Window::new(5.0, 9.0));
    set(&mut sim, windows);
    sim.plan();
    assert_eq!((drawn(&sim), sim.report(0).state), (vec![0, 1], State::Complete));
}

/// They share it, so one without a window leaves the others without one, too.
#[test]
fn a_stack_in_colour_is_seen_when_the_window_of_its_colours_is_known() {
    let mut info = stack(3, 1);
    (info.semantics, info.voxel) = (Semantics::Rgb, VoxelType::U8);
    let first = View::first(&info);
    let mut sim = Simulation::new(info, &[Look::Z, Look::Volume], limits(256));
    let mut set = |windows: [Option<Window>; 3]| {
        sim.set(|view| {
            view.channels.clone_from(&first.channels);
            for (channel, window) in view.channels.iter_mut().zip(windows) {
                channel.window = window.or(channel.window);
            }
        });
        sim.settle();
        assert_eq!(sim.missing(0) + sim.missing(1), 0, "everything has been loaded");
        (sim.last.report.channels.clone(), [0, 1].map(|viewport| sim.report(viewport).state))
    };
    let dark = Some(Window::new(0.0, 40.0));
    for windows in [[None; 3], [dark, None, dark]] {
        assert_eq!(set(windows), (vec![], [State::Loading; 2]), "{windows:?}");
    }
    assert_eq!(set([dark; 3]), (vec![0, 1, 2], [State::Complete; 2]));
}

#[test]
fn lines_show_the_slices_of_the_other_viewports() {
    let count = |looks: &[Look], crosshair: bool| {
        let mut sim = Simulation::new(stack(1, 1), looks, limits(256));
        sim.set(|view| view.crosshair = crosshair);
        sim.plan();
        let lines = &sim.last.frame.lines;
        // Every line has its dark edge, and in a viewport all edges are under all lines.
        for viewport in lines.chunk_by(|a, b| a.clip == b.clip) {
            let (edges, lines) = viewport.split_at(viewport.len() / 2);
            assert!(edges.iter().all(|line| line.color == Rgb::BLACK));
            assert!(lines.iter().all(|line| line.color == sim.planner.stage().lines));
        }
        lines.len() / 2
    };
    assert_eq!(count(&[Look::Z], true), 0, "there is no other slice");
    assert_eq!(count(&[Look::Volume], true), 0);
    assert_eq!(count(&[Look::Z, Look::Y], true), 4, "one line in each, with a gap");
    assert_eq!(count(&[Look::Z, Look::Y, Look::X, Look::Volume], true), 12 + 12);
    assert_eq!(count(&[Look::Z, Look::Y, Look::X, Look::Volume], false), 0);
}

#[test]
fn a_volume_is_loaded_ahead_only_for_somebody_who_moves_through_time() {
    let mut sim = Simulation::new(stack(1, 9), &[Look::Volume], limits(256));
    sim.settle();
    let mut sim = {
        sim.set(|view| view.time = 1);
        sim.plan();
        assert!(sim.missing(0) > 0);
        sim
    };
    sim.settle();
    for time in 2..7 {
        sim.set(|view| view.time = time);
        sim.plan();
        assert_eq!(sim.missing(0), 0, "time {time}");
    }
}

/// Somebody drags, and is somewhere else in each frame. A decoder needs several frames to get to a place,
/// so what it has begun must stay wanted, or it would begin again and again for nothing.
#[test]
fn whoever_goes_fast_through_a_video_sees_about_half_of_what_is_decoded() {
    const FRAMES: u32 = 240;
    let flat = |x, y| UVec3::new(x, y, 1);
    let info = source(flat(2048, 1024), &[flat(1, 1), flat(2, 2), flat(4, 4), flat(8, 8)]);
    let info = SourceInfo { times: 400, is_film: true, ..info };
    for each in [3, 6, 10, 17] {
        let mut sim = Simulation::new(info.clone(), &[Look::Z], limits(256));
        sim.settle();
        let mut shown = Vec::new();
        for frame in 1..FRAMES {
            sim.set(|view| view.time = frame * 17 % 400);
            if frame % each == 0 {
                // All chunks of a picture come at the same time.
                let time = sim.open.first().map(|job| job.request.key.time);
                let is_next = |job: &Job| Some(job.request.key.time) == time;
                while let Some(at) = sim.open.iter().position(is_next) {
                    sim.arrive(at);
                }
            }
            sim.plan();
            shown.push(sim.last.report.shown.time);
        }
        shown.dedup();
        let decoded = (FRAMES / each) as usize;
        assert!(shown.len() * 2 >= decoded, "{} of {decoded} are shown", shown.len());
    }
}

/// Requests start only when the screen is refreshed, and whatever is asked for then is there after the next
/// refresh at the earliest. So one picture on its way is not enough for one at each refresh.
#[test]
fn a_video_that_plays_has_a_new_picture_at_each_refresh() {
    let mut info = source(UVec3::new(1024, 768, 1), &[UVec3::ONE]);
    (info.times, info.is_film) = (200, true);
    // Twelve blocks for each picture, as in one of 1920 × 1080 pixels.
    info.levels[0].chunk = ChunkShape { x: 256, y: 256, z: 1, c: 1, t: 1 };
    let loading = LoadLimits { jobs: 24, bytes: 128 << 20 };
    let mut sim = Simulation::new(info, &[Look::Z], Limits { loading, ..limits(256) });
    sim.set(|view| view.playing = Some(Playing::Time));
    sim.settle();
    let mut coming = Vec::new();
    let mut shown = Vec::new();
    for _ in 0..100 {
        let time = sim.last.report.shown.time;
        shown.push(time);
        sim.set(|view| view.time = time + 1);
        for id in coming {
            if let Some(at) = sim.open.iter().position(|job| job.id == id) {
                sim.arrive(at);
            }
        }
        coming = sim.open.iter().map(|job| job.id).collect();
        sim.plan();
    }
    let steps: Vec<_> = shown.windows(2).map(|pair| pair[1] - pair[0]).collect();
    assert!(steps[5..].iter().all(|step| *step == 1), "{shown:?}");
}

/// All levels are made from one decoded picture, and a decoder goes forwards. If a coarse picture of
/// each step came first, it would have to go through the same steps twice.
#[test]
fn of_a_video_only_the_level_on_screen_is_loaded_and_one_step_after_the_other() {
    let flat = |x, y| UVec3::new(x, y, 1);
    let info = source(flat(2048, 1024), &[flat(1, 1), flat(2, 2), flat(4, 4), flat(8, 8)]);
    let info = SourceInfo { times: 40, is_film: true, ..info };
    let mut sim = Simulation::new(info, &[Look::Z], limits(256));
    let mut level = None;
    for playing in [None, Some(Playing::Time)] {
        let mut times = Vec::new();
        for time in 0..12 {
            sim.set(|view| (view.time, view.playing) = (time, playing));
            sim.plan();
            while let Some(job) = sim.open.first() {
                let key = job.request.key;
                assert_eq!(*level.get_or_insert(key.level), key.level, "at {time}");
                times.push(key.time);
                sim.arrive(0);
                sim.plan();
            }
            assert_eq!(sim.report(0).state, State::Complete);
        }
        // Before somebody has moved, the one before is as likely as the next one.
        assert!(times.is_sorted(), "{times:?}");
    }
    assert!(level > Some(0), "some levels are finer than the screen");
    // What is there is drawn until the finer level of somebody who comes closer has arrived.
    sim.set(|view| view.playing = None);
    sim.planner.gesture(0, Gesture::Zoom { factor: 4.0, x: 200.0, y: 150.0 });
    sim.plan();
    assert!(sim.missing(0) > 0);
    let windows: Vec<_> = sim.last.frame.passes[0].windows.iter().map(|it| it.level).collect();
    assert!(windows.contains(&level.unwrap()), "{windows:?}");
}

#[derive(Clone, Debug)]
enum Step {
    Arrive(usize),
    Fail(usize, Failure),
    Retry,
    Wait,
    Focus(f64, f64, f64),
    Time(u32),
    Looks(u8),
    Channels(u32),
    Zoom(f64, f64),
    Pan(f64, f64),
    Orbit(f64, f64),
    Clip(f64, f64),
    Play(Option<Playing>, Option<f64>),
}

fn step() -> impl Strategy<Value = Step> {
    let failure = prop_oneof![
        4 => Just(Failure::Server),
        4 => Just(Failure::Offline),
        1 => Just(Failure::Damaged),
        1 => Just(Failure::SignedOut),
    ];
    prop_oneof![
        8 => (0_usize..100).prop_map(Step::Arrive),
        3 => (0_usize..100, failure).prop_map(|(index, failure)| Step::Fail(index, failure)),
        1 => Just(Step::Retry),
        2 => Just(Step::Wait),
        1 => (0.0..512.0, 0.0..384.0, 0.0..48.0).prop_map(|(x, y, z)| Step::Focus(x, y, z)),
        1 => (0_u32..5).prop_map(Step::Time),
        1 => (0_u8..5).prop_map(Step::Looks),
        1 => (0_u32..5).prop_map(Step::Channels),
        1 => (0.1..8.0, 0.0..400.0).prop_map(|(f, x)| Step::Zoom(f, x)),
        1 => (-200.0..200.0, -200.0..200.0).prop_map(|(x, y)| Step::Pan(x, y)),
        1 => (-200.0..200.0, -200.0..200.0).prop_map(|(x, y)| Step::Orbit(x, y)),
        1 => (0.0..1.0, 0.0..1.0).prop_map(|(a, b)| Step::Clip(a, b)),
        1 => (
            prop::option::of(prop_oneof![Just(Playing::Z), Just(Playing::Time)]),
            prop::option::of(0.0..600.0),
        )
            .prop_map(|(playing, step_ms)| Step::Play(playing, step_ms)),
    ]
}

impl Simulation {
    /// Somebody does something, or the server does. `every` is how the channels are shown.
    fn take(&mut self, step: Step, every: &[ChannelView]) {
        match step {
            Step::Arrive(index) => self.arrive(index),
            Step::Fail(index, failure) => {
                if let Some(at) = index.checked_rem(self.open.len()) {
                    self.planner.failed(self.open.remove(at).id, failure, self.now);
                }
            }
            Step::Retry => self.planner.retry(),
            Step::Wait => self.now += 150.0,
            Step::Focus(x, y, z) => self.set(|view| view.focus = DVec3::new(x, y, z)),
            Step::Time(time) => self.set(|view| view.time = time),
            Step::Channels(count) => {
                let channels = every.iter().take(count as usize).cloned().collect();
                self.set(|view| view.channels = channels);
            }
            Step::Looks(which) => {
                let looks: &[Look] = match which {
                    0 => &[Look::Z],
                    1 => &[Look::X],
                    2 => &[Look::Volume],
                    3 => &[Look::Z, Look::Y, Look::X, Look::Volume],
                    _ => &[Look::Volume, Look::Z],
                };
                self.planner.set_stage(stage(looks));
            }
            Step::Zoom(factor, x) => {
                self.planner.gesture(0, Gesture::Zoom { factor, x, y: 100.0 });
            }
            Step::Pan(dx, dy) => self.planner.gesture(0, Gesture::Pan { dx, dy }),
            Step::Orbit(dx, dy) => self.planner.gesture(0, Gesture::Orbit { dx, dy }),
            Step::Clip(a, b) => {
                self.set(|view| view.volume.clip[2] = [a.min(b), a.max(b)]);
            }
            Step::Play(playing, step_ms) => {
                self.set(|view| (view.playing, view.step_ms) = (playing, step_ms));
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 90, ..ProptestConfig::default() })]

    /// Any sequence of changes and accidents, with blocks arriving in any order, keeps memory
    /// and pages in agreement. Once the server is well, it ends in a complete picture.
    #[test]
    fn every_history_ends_complete(
        steps in prop::collection::vec(step(), 1..120),
        mib in prop_oneof![Just(32_u64), Just(64), Just(200)],
        is_deep: bool,
        is_picture: bool,
    ) {
        let mut info = stack(4, 5);
        if is_deep {
            for level in &mut info.levels {
                level.chunk = ChunkShape { x: 64, y: 64, z: 64, c: 1, t: 1 };
            }
        }
        if is_picture {
            info.semantics = Semantics::Rgb;
        }
        let every = [0, 1, 2, 3].map(|channel| ChannelView {
            window: Some(Window::new(0.0, 100.0)),
            ..ChannelView::first(&info, channel)
        });
        let mut sim = Simulation::new(info, &[Look::Z], limits(mib));
        for step in steps {
            sim.take(step, &every);
            sim.plan();
        }
        sim.settle();
        sim.planner.retry();
        sim.settle();
        for report in &sim.last.report.viewports {
            prop_assert_eq!(report.state, State::Complete, "{:?}", report);
        }
        prop_assert_eq!((sim.last.report.loading, sim.last.report.problem), (0, None));
        let view = sim.planner.view().unwrap();
        let channels: Vec<_> = view.channels.iter().map(|c| c.channel).collect();
        prop_assert_eq!(&sim.last.report.channels, &channels);
        prop_assert_eq!(sim.last.report.shown, Moment::of(sim.planner.source().unwrap(), view));
    }
}

/// Coarser bricks reach further beyond the picture.
#[test]
fn only_what_stands_in_for_the_wanted_level_counts_for_the_range() {
    let mut sim = Simulation::new(stack(1, 1), &[Look::Z], limits(256));
    sim.content = Some(Rc::new(|key| {
        let range = Some((0.0, f64::from(key.level)));
        BrickStats { range, has_missing: false, absent: false, parts: 0 }
    }));
    for (level, largest) in [(3, 3.0), (2, 2.0), (0, 0.0)] {
        sim.send(|job| job.request.key.level >= level);
        assert_eq!(sim.report(0).channels[0].range, Some([0.0, largest]));
    }
}
