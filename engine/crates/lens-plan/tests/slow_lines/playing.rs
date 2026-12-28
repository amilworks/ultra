//! Somebody watches a time series or a stack. If the view plays by itself, the next step comes
//! once its time has come and the last one has been seen, as in the interface.

use lens_core::{Failure, view::Playing};

use super::*;

const SLOW: Line = Line { latency_ms: 30.0, mbit: 20.0 };

/// What is seen of a view that plays.
#[derive(Debug, Default)]
struct Played {
    ms: f64,
    /// The longest time from one step to the next.
    longest: f64,
    /// Refreshes of the screen that showed a step with holes, and one without all its details in
    /// the first viewport.
    holes: u32,
    coarse: u32,
}

fn is_on_screen(browser: &Browser) -> bool {
    let (shown, view) = (browser.plan.report.shown, browser.planner.view().unwrap());
    shown.time == view.time && shown.slices == view.focus.round().as_ivec3()
}

/// Whether there is something to see of all that a step changes. A step through slices changes only
/// the first viewport.
fn has_no_holes(browser: &Browser) -> bool {
    match browser.planner.view().unwrap().playing {
        Some(Playing::Z) => is_there(&browser.plan),
        _ => covered(&browser.plan),
    }
}

/// Begins to play a series at this time point, once that is there.
fn open(info: SourceInfo, look: Look, line: Line, time: u32) -> Browser {
    let channels = info.channels.len();
    let mut browser = Browser::new(info, &[look], channels, line);
    browser.set(|view| (view.time, view.playing) = (time, Some(Playing::Time)));
    browser.until(complete);
    browser
}

/// Takes so many steps, one in `beat` milliseconds or slower. The first time follows the last.
fn play(browser: &mut Browser, steps: u32, beat: f64) -> Played {
    let [.., depth, _, times] = browser.size(0);
    let (mut played, start) = (Played::default(), browser.now);
    for _ in 0..steps {
        let step_at = browser.now;
        browser.set(|view| match view.playing {
            Some(Playing::Z) => view.focus.z = (view.focus.z + 1.0) % f64::from(depth),
            _ => view.time = (view.time + 1) % times,
        });
        while browser.now < step_at + beat || !is_on_screen(browser) || !has_no_holes(browser) {
            browser.run(browser.now + FRAME);
            if is_on_screen(browser) {
                played.holes += u32::from(!has_no_holes(browser));
                played.coarse += u32::from(!is_sharp(&browser.plan));
            }
            assert!(browser.now < step_at + 5000.0, "it stands still: {:?}", browser.plan.report);
        }
        played.longest = played.longest.max(browser.now - step_at);
    }
    Played { ms: browser.now - start, ..played }
}

/// One slice with 2 MB for each channel, in tiles.
fn series(times: u32, channels: usize) -> SourceInfo {
    let size = UVec3::new(1024, 1024, 1);
    let mut info = source(size, VoxelType::U16, &halved(4, UVec3::new(1, 1, 0)), |s| {
        s.min(UVec3::new(256, 256, 1))
    });
    (info.times, info.channels) = (times, vec![ChannelInfo::default(); channels]);
    info
}

/// A stack of slices with 2 MB each, at many time points.
fn stacks() -> SourceInfo {
    let size = UVec3::new(1024, 1024, 40);
    let mut info = source(size, VoxelType::U16, &halved(3, UVec3::new(1, 1, 0)), |s| {
        s.min(UVec3::new(512, 512, 1))
    });
    info.times = 200;
    info
}

/// A scan at many time points.
fn scans() -> SourceInfo {
    SourceInfo { times: 30, ..scan() }
}

/// The same with 16 slices' worth of samples in each chunk of the coarse level.
fn thick() -> SourceInfo {
    let size = UVec3::new(512, 512, 200);
    let mut info = source(size, VoxelType::U16, &halved(2, UVec3::ONE), |s| {
        if s == size { s.with_z(1) } else { UVec3::new(256, 256, 64) }
    });
    info.times = 30;
    info
}

#[test]
fn every_step_of_a_view_that_plays_is_seen_without_holes() {
    for line in [HOME, CAMPUS, GIGABIT] {
        let info = SourceInfo { times: 40, ..functional() };
        let played = play(&mut open(info, Look::Volume, line, 0), 100, 100.0);
        assert_eq!(played.holes, 0, "{played:?}");
    }
}

/// The line needs 170 ms for a step. Without waiting, one would come with all its details, and the
/// next one without.
#[test]
fn a_series_that_plays_does_not_change_between_coarse_and_sharp() {
    let info = series(60, 2);
    let alone = 60.0 * bytes_of_a_slice(&info, 0) / CAMPUS.bytes_per_ms();
    let mut browser = open(info, Look::Z, CAMPUS, 0);
    let [first, second] = [0, 1].map(|_| play(&mut browser, 60, 96.0));
    assert_eq!((first.coarse, second.coarse), (0, 0));
    assert!(first.ms < 1.25 * alone, "{first:?}, and the line needs {alone} ms");
    assert!(second.ms < 60.0 * 100.0, "all of them are there: {second:?}");
}

/// The volume beside it needs the line for seconds. If only the image on screen could pass it, the
/// next one would always come too late, and be shown without its details.
#[test]
fn a_stack_that_plays_does_not_wait_for_the_volume_beside_it() {
    for connections in [HTTP_1, HTTP_2] {
        let mut browser = Browser::new(scan(), &FOUR_UP, 1, HOME).with_workers(connections);
        browser.run(3000.0);
        browser.set(|view| view.playing = Some(Playing::Z));
        // The first steps share the line with what is on its way already.
        let first = play(&mut browser, 4, 500.0);
        let others = play(&mut browser, 16, 500.0);
        assert!(!complete(&browser.plan), "the volume is there too early to tell anything");
        assert_eq!(others.coarse, 0, "{others:?} after {first:?}");
    }
}

/// The server reads the whole file before there is anything to see of the volume.
#[test]
fn a_stack_plays_beside_a_volume_that_is_still_empty() {
    let size = UVec3::new(1024, 1024, 600);
    let info = without_levels(size, &halved(4, UVec3::ONE), TILES);
    let mut browser = Browser::new(info, &FOUR_UP, 1, CAMPUS).with_workers(HTTP_2);
    browser.disk = Some(DISKS[0] * 1000.0);
    browser.run(2000.0);
    browser.set(|view| view.playing = Some(Playing::Z));
    let played = play(&mut browser, 4, 500.0);
    assert!(!covered(&browser.plan), "the volume is there too early to tell anything");
    assert!(played.longest < 1000.0, "{played:?}");
}

#[test]
fn after_the_last_step_the_first_comes_in_time() {
    let mut browser = open(series(40, 1), Look::Z, CAMPUS, 30);
    let played = play(&mut browser, 20, 200.0);
    assert!(played.longest < 200.0 + 2.0 * FRAME, "{played:?}");
}

/// Goes on for a frame, with a server that fails at one time point.
fn run_without(browser: &mut Browser, lost: u32) {
    browser.run(browser.now + FRAME);
    browser.transfers.retain(|sent| sent.chunks.iter().all(|(_, [.., t])| *t != lost));
    let jobs = browser.jobs.extract_if(.., |(job, _)| job.request.key.time == lost);
    for (job, _) in jobs {
        browser.planner.failed(job.id, Failure::Server, browser.now);
    }
}

/// After a few tries it is shown as it is.
#[test]
fn a_step_that_cannot_be_loaded_does_not_end_playing() {
    const LOST: u32 = 12;
    let mut browser = open(series(20, 1), Look::Z, CAMPUS, 0);
    for time in 1..15 {
        let step_at = browser.now;
        browser.set(|view| view.time = time);
        while !is_on_screen(&browser) || !covered(&browser.plan) {
            run_without(&mut browser, LOST);
            assert!(browser.now < step_at + 5000.0, "{:?}", browser.plan.report);
        }
        let state = browser.plan.report.viewports[0].state;
        assert_eq!(state == State::Incomplete, time == LOST, "{time}: {state:?}");
    }
}

/// A video waits for all of a step. If the view is late, the rest of that waits for the next one.
#[test]
fn a_step_gets_its_details_although_the_next_one_cannot_be_loaded() {
    let mut browser = open(series(20, 3), Look::Z, HOME, 0);
    let start = browser.now;
    browser.set(|view| view.time = 1);
    while !is_on_screen(&browser) || !complete(&browser.plan) {
        run_without(&mut browser, 2);
        assert!(browser.now < start + 10_000.0, "{:?}", browser.plan.report);
    }
}

/// Somebody goes through time by hand. If the next slices were as urgent as the next time points,
/// nothing would get sharp.
#[test]
fn time_does_not_wait_for_slices_that_nobody_asked_for() {
    let mut browser = Browser::new(stacks(), &[Look::Z], 1, HOME);
    browser.until(complete);
    let seen = scrub_every(&mut browser, 500.0, 60, |view, step| view.time = step);
    assert!(seen.sharp > 0.9, "{seen:?}");
}

/// Somebody goes through slices while time plays, faster than the line. If each slice were dropped
/// for the next one, the picture would stand still until they stop.
#[test]
fn slices_that_somebody_goes_through_while_time_plays_are_seen() {
    for (info, line) in [(stacks(), SLOW), (scans(), HOME)] {
        let mut browser = open(info, Look::Z, line, 0);
        let seen = scrub_every(&mut browser, 32.0, 100, |view, step| {
            (view.time, view.focus.z) = (step / 6, f64::from(step * 7 % 40));
        });
        assert!(seen.freeze < 1000.0, "{seen:?}");
    }
}

/// A video may begin before anything is there.
#[test]
fn the_first_picture_comes_as_soon_if_the_view_plays() {
    let info = thick();
    let alone = HOME.latency_ms + bytes_of_a_slice(&info, 0) / HOME.bytes_per_ms();
    for playing in [Playing::Time, Playing::Z] {
        let mut browser = Browser::new(info.clone(), &[Look::Z], 1, HOME);
        browser.set(|view| view.playing = Some(playing));
        let first = browser.until(covered);
        assert!(first < 2.0 * alone, "{playing:?}: {first} ms instead of {alone} ms");
    }
}

/// A coarse chunk has many slices of one time point, and none of the next.
#[test]
fn a_slice_that_plays_through_time_needs_no_thick_chunks() {
    for (info, line) in [(thick(), HOME), (scans(), SLOW)] {
        let alone = 25.0 * bytes_of_a_slice(&info, 0) / line.bytes_per_ms();
        let played = play(&mut open(info, Look::Z, line, 0), 25, 96.0);
        assert!(played.ms < 1.5 * alone, "{played:?}, and the line needs {alone} ms");
    }
}

/// The volume needs the thick chunks anyway, and all three slices are in them.
#[test]
fn slices_beside_a_volume_that_plays_come_with_it() {
    let info = scans();
    let volume = info.levels[2].geometry.size.as_dvec3().element_product() * 2.0;
    let alone = 10.0 * volume / SLOW.bytes_per_ms();
    let mut browser = Browser::new(info, &FOUR_UP, 1, SLOW);
    browser.set(|view| view.playing = Some(Playing::Time));
    browser.until(covered);
    let played = play(&mut browser, 10, 96.0);
    assert!(played.ms < 1.2 * alone, "{played:?}, and the volumes need {alone} ms");
}

/// At rest it is finer than its size allows. If a step waited for that, too, each would take the
/// longest time that the view waits for details.
#[test]
fn a_mostly_empty_volume_plays_as_quickly_as_what_fits_arrives() {
    let cubes = |_| UVec3::splat(128);
    let mut info = source(UVec3::splat(1024), VoxelType::U16, &halved(4, UVec3::ONE), cubes);
    info.times = 30;
    let mut browser = Browser::new(info, &[Look::Volume], 1, GIGABIT);
    browser.is_empty = |(_, [x, y, z, ..])| x != y || y != z;
    let level = |plan: &Plan| plan.report.viewports[0].detail.level;
    browser.until(complete);
    assert_eq!(level(&browser.plan), 0);
    browser.set(|view| view.playing = Some(Playing::Time));
    browser.until(|plan| plan.report.loading == 0 && complete(plan));
    let played = play(&mut browser, 10, 100.0);
    assert!(played.longest < 300.0 && played.holes == 0, "{played:?}");
    assert_eq!(level(&browser.plan), 1);
}

/// What slices across x and y need is small if it is in chunks of its own. Shared with it, the line
/// would bring the next steps later, and the details of this one too late.
#[test]
fn chunks_for_slices_across_x_and_y_do_not_hold_up_a_series_that_plays() {
    let film = |size: UVec3, levels| SourceInfo {
        times: 60,
        ..without_levels(size, &halved(levels, UVec3::ONE), size.with_z(1))
    };
    let (small, large) = (film(UVec3::new(512, 512, 100), 3), film(UVec3::new(1024, 1024, 40), 4));
    for (info, looks, mbit) in [
        (&small, &FOUR_UP[..], 25.0),
        (&small, &FOUR_UP, 50.0),
        (&small, &FOUR_UP, 100.0),
        (&small, &[Look::Y], 25.0),
        (&large, &FOUR_UP, 25.0),
    ] {
        let [flat, plain] = [with_flat_chunks(info.clone()), info.clone()].map(|info| {
            let line = Line { mbit, ..HOME };
            let mut browser = Browser::new(info, looks, 1, line).with_workers(HTTP_1);
            browser.set(|view| view.playing = Some(Playing::Time));
            browser.until(covered);
            play(&mut browser, 40, 96.0)
        });
        assert!(flat.ms < 1.2 * plain.ms, "{flat:?} instead of {plain:?} at {mbit} Mbit/s");
    }
}

/// While the details of a step are on their way, a coarse chunk that has many more is there, too.
#[test]
fn steps_that_share_a_coarse_chunk_play_faster_than_their_details_come() {
    let size = UVec3::new(512, 512, 1);
    let mut film = source(size, VoxelType::U16, &halved(3, UVec3::new(1, 1, 0)), |size| size);
    film.times = 128;
    film.levels[2].chunk.t = 64;
    let line = Line { mbit: 10.0, ..SLOW };
    for (info, playing) in [(scan(), Playing::Z), (film, Playing::Time)] {
        let details = 40.0 * bytes_of_a_slice(&info, 0) / line.bytes_per_ms();
        let mut browser = Browser::new(info, &[Look::Z], 1, line);
        browser.set(|view| view.playing = Some(playing));
        browser.until(complete);
        let played = play(&mut browser, 40, 96.0);
        assert!(played.ms < 0.5 * details, "{played:?}, and their details need {details} ms");
    }
}
