//! A view that goes through time or slices by itself.

use std::collections::BTreeSet;

use super::*;

/// Which time points are in memory, and which slices across z.
fn loaded(info: SourceInfo, looks: &[Look], begin: impl FnOnce(&mut View)) -> [Vec<u32>; 2] {
    let mut sim = Simulation::new(info, looks, limits(512));
    sim.dense = true;
    sim.set(begin);
    sim.settle();
    let mut found = [BTreeSet::new(), BTreeSet::new()];
    for (shape, key) in sim.places.values() {
        found[0].insert(key.time);
        if *shape == BrickShape::planar(Axis::Z) && key.level == 0 {
            found[1].insert(key.coord[2]);
        }
    }
    found.map(|numbers| numbers.into_iter().collect())
}

/// Nothing is loaded before the present one, or along another axis: nobody will go there.
#[test]
fn the_next_ten_steps_are_loaded_and_after_the_last_the_first() {
    let planes = [Look::Z, Look::X];
    for (looks, slice) in [(&planes[..], Some(24)), (&[Look::Volume], None)] {
        let [times, slices] = loaded(stack(1, 30), looks, |view| {
            (view.time, view.playing) = (25, Some(Playing::Time));
        });
        assert_eq!(times, (0..6).chain(25..30).collect::<Vec<_>>());
        assert_eq!(slices, slice.into_iter().collect::<Vec<_>>());
    }

    let [times, slices] = loaded(stack(1, 30), &planes, |view| {
        (view.focus.z, view.playing) = (44.0, Some(Playing::Z));
    });
    assert_eq!(times, [0]);
    assert_eq!(slices, (0..7).chain(44..48).collect::<Vec<_>>());

    let [times, _] = loaded(stack(1, 3), &planes, |view| view.playing = Some(Playing::Time));
    assert_eq!(times, [0, 1, 2]);
}

/// Somebody who has gone on may do so again. A view that plays will, so it needs all of the next
/// steps before a volume.
#[test]
fn the_next_steps_are_as_urgent_as_details_while_a_view_plays() {
    for (playing, rank) in [(None, 3), (Some(Playing::Z), 1)] {
        let mut info = source(UVec3::new(512, 384, 48), &[UVec3::ONE, UVec3::new(16, 16, 1)]);
        for level in &mut info.levels {
            level.chunk = ChunkShape { x: 256, y: 256, z: 1, c: 1, t: 1 };
        }
        let mut sim = Simulation::new(info, &[Look::Z], limits(256));
        sim.settle();
        sim.set(|view| (view.focus.z, view.playing) = (36.0, playing));
        let mut ranks = BTreeSet::new();
        for _ in 0..9 {
            sim.plan();
            let next = sim.last.start.iter().filter(|job| job.request.key.coord[2] > 36);
            ranks.extend(next.map(|job| (job.request.key.level, job.rank)));
            while !sim.open.is_empty() {
                sim.arrive(0);
            }
        }
        assert_eq!(ranks, [(0, rank), (1, rank)].into(), "{playing:?}");
    }
}

/// The level of the first viewport while time plays.
fn level(info: SourceInfo, looks: &[Look], mib: u64, step_ms: Option<f64>) -> u32 {
    let mut sim = Simulation::new(info, looks, limits(mib));
    sim.dense = true;
    sim.set(|view| {
        view.volume.detail = Detail::Full;
        (view.playing, view.step_ms) = (Some(Playing::Time), step_ms);
    });
    sim.settle();
    let report = sim.report(0);
    assert_eq!((report.state, report.detail.limited), (State::Complete, false), "{report:?}");
    assert_eq!(report.detail.keeps_pace, report.detail.level > 0, "{report:?}");
    report.detail.level
}

/// A step of level 0 needs 21 MiB, and one of level 1 needs 5. Without room for the next steps, each
/// would be asked for when it should be on screen. The line has time for either.
#[test]
fn what_keeps_its_pace_has_room_for_the_next_steps() {
    let volume = |times, mib, step_ms| level(stack(1, times), &[Look::Volume], mib, step_ms);
    assert_eq!(volume(30, 512, Some(1000.0)), 0);
    assert_eq!(volume(30, 64, Some(1000.0)), 1);
    assert_eq!(volume(30, 64, None), 0, "somebody makes a video of it");
    assert_eq!(volume(30, 64, Some(f64::NAN)), 0, "nobody has said how fast");
    assert_eq!(volume(1, 64, Some(10.0)), 0, "there is no other step");
    assert_eq!(level(stack(1, 30), &[Look::Z, Look::X], 64, Some(100.0)), 0, "slices are small");
}

/// A volume that nobody plays stays as it is while slices go by.
#[test]
fn only_what_plays_gets_coarser() {
    let mut sim = Simulation::new(stack(1, 2), &[Look::Volume, Look::Z], limits(64));
    sim.dense = true;
    sim.set(|view| view.volume.detail = Detail::Full);
    for playing in [None, Some(Playing::Z)] {
        sim.set(|view| (view.playing, view.step_ms) = (playing, Some(100.0)));
        sim.settle();
        assert_eq!([0, 1].map(|at| sim.report(at).detail.level), [0, 0], "{playing:?}");
    }
}

/// While a volume that fills the memory is on screen, there is no room for the details of the next
/// one, and they will not arrive. Nobody may take the one before for what was asked for.
#[test]
fn a_picture_that_is_held_is_not_the_exact_one() {
    let mut sim = Simulation::new(stack(1, 9), &[Look::Volume], limits(8));
    sim.dense = true;
    sim.set(|view| view.playing = Some(Playing::Time));
    sim.settle();
    sim.set(|view| view.time = 1);
    sim.send(|_| true);
    let on_screen = |sim: &Simulation| {
        let ViewportReport { state, exact, .. } = sim.report(0);
        (sim.last.report.shown.time, *state, *exact)
    };
    assert_eq!(on_screen(&sim), (0, State::Incomplete, false));
    sim.settle();
    assert_eq!(on_screen(&sim), (1, State::Complete, true));
}
