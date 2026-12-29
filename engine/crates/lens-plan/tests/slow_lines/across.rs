//! Slices across x and y of a stack whose images are chunks. The server may have level 0 once more
//! in chunks for them.

use lens_core::view::Playing;

use super::*;

/// How somebody works from home, in an institute, and beside the server.
const LINES: [Line; 3] = [
    Line { latency_ms: 20.0, mbit: 50.0 },
    Line { latency_ms: 10.0, mbit: 200.0 },
    Line { latency_ms: 1.0, mbit: 8000.0 },
];

fn open(info: SourceInfo, looks: &[Look], line: Line) -> Browser {
    Browser::new(info, looks, 1, line).with_workers(HTTP_1)
}

/// The eight slices of a stack of 1024 × 1024 × 300 that are loaded together.
const SLICES: f64 = 8.0 * 1024.0 * 300.0 * 2.0;

/// All 600 MB of the images take half a minute with 200 Mbit/s.
#[test]
fn a_slice_across_a_stack_does_not_need_every_image_if_it_has_chunks_of_its_own() {
    let info = with_flat_chunks(stack(1024, 300));
    let coarsest = info.levels[3].geometry.size.as_dvec3().element_product() * 2.0;
    for line in LINES {
        for look in [Look::X, Look::Y] {
            let mut browser = open(info.clone(), &[look], line);
            let ms = browser.until(complete);
            assert_eq!(bytes_that_came(&browser), coarsest + SLICES);
            let alone = (coarsest + SLICES) / line.bytes_per_ms() + 2.0 * line.latency_ms;
            assert!(ms < alone + 4.0 * FRAME, "{ms} ms instead of {alone} ms, {look:?}");
        }
    }
    let ms = open(stack(1024, 300), &[Look::Y], LINES[1]).until(complete);
    assert!(ms > 25_000.0, "{ms} ms without them");
}

/// Somebody goes there from slices across z. The browser has the coarsest level, because the range
/// of the values was read from it.
#[test]
fn a_slice_across_a_stack_has_something_to_show_at_once() {
    let size = UVec3::new(512, 512, 448);
    let info = with_flat_chunks(without_levels(size, &halved(3, UVec3::ONE), size.with_z(1)));
    for line in LINES {
        let mut browser = open(info.clone(), &[Look::Z], line);
        browser.until(complete);
        browser.cache.extend((0..4).map(|z| (2, [0, 0, z, 0, 0])));
        browser.planner.set_stage(stage(&[Look::Y]));
        let ms = browser.until(covered);
        assert!(ms < 2.0 * FRAME, "{ms} ms, {} Mbit/s", line.mbit);
    }
}

/// Somebody presses a key twice a second, then holds it, and lets go.
#[test]
fn the_next_slices_across_a_stack_are_there_before_somebody_gets_to_them() {
    for line in LINES {
        let info = with_flat_chunks(stack(1024, 300));
        let mut browser = open(info, &[Look::Y], line);
        browser.set(|view| view.focus.y = 100.0);
        browser.until(complete);
        browser.run(browser.now + 1000.0);
        let step = |view: &mut View, _| view.focus.y += 1.0;
        let pressed = scrub_every(&mut browser, 500.0, 40, step);
        assert!(pressed.sharp > 0.99, "{} Mbit/s: {pressed:?}", line.mbit);
        let held = scrub_every(&mut browser, 33.0, 90, step);
        assert!(held.seen >= 85 && held.freeze < 100.0, "{} Mbit/s: {held:?}", line.mbit);
        // Whoever goes on would have to wait for what they pass. So details come after a moment.
        let ms = browser.until(complete);
        let alone = SLICES / line.bytes_per_ms();
        assert!(ms < 300.0 + 1.1 * alone, "{ms} ms after the last one, {} Mbit/s", line.mbit);
    }
}

#[test]
fn a_stack_plays_along_every_axis() {
    for (playing, look) in [(Playing::X, Look::X), (Playing::Y, Look::Y)] {
        let mut browser = open(with_flat_chunks(stack(1024, 300)), &[look], LINES[1]);
        browser.set(|view| (view.focus, view.playing) = (DVec3::splat(100.0), Some(playing)));
        browser.until(complete);
        let axis = look.normal().unwrap().index();
        let played = scrub_every(&mut browser, 100.0, 60, |view, _| view.focus[axis] += 1.0);
        assert!(played.sharp > 0.99, "{played:?}");
    }
}

/// The volume is of use for a slice only once it has all of a level, in every channel.
#[test]
fn slices_stay_sharp_while_the_volume_beside_them_arrives() {
    let mut info = with_flat_chunks(stack(512, 200));
    info.channels = vec![ChannelInfo::default(); 2];
    let mut browser = Browser::new(info, &FOUR_UP, 2, LINES[1]).with_workers(HTTP_1);
    let are_sharp =
        |plan: &Plan| plan.report.viewports[..3].iter().all(|slice| slice.state == State::Complete);
    browser.until(are_sharp);
    while !complete(&browser.plan) {
        browser.run(browser.now + FRAME);
        assert!(are_sharp(&browser.plan), "coarse again after {} ms", browser.now);
    }
}

/// It has every sample. Nothing has to be sent again in other chunks.
#[test]
fn slices_beside_a_volume_that_is_there_are_there_as_well() {
    let mut browser = open(with_flat_chunks(stack(512, 200)), &FOUR_UP, LINES[1]);
    browser.until(complete);
    browser.run(browser.now + 1000.0);
    let bytes = bytes_that_came(&browser);
    for place in [DVec3::new(20.0, 400.0, 9.0), DVec3::new(499.0, 33.0, 180.0)] {
        browser.set(|view| view.focus = place);
        let ms = browser.until(complete);
        assert!(ms < 2.0 * FRAME, "{ms} ms to {place}");
        browser.run(browser.now + 1000.0);
    }
    assert_eq!(bytes_that_came(&browser), bytes);
}
