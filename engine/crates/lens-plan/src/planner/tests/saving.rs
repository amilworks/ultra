//! Slices beside other pictures on a phone.

use std::collections::BTreeSet;

use lens_core::glam::UVec2;

use super::*;
use crate::report::Saving;

const PHONE: Option<u64> = Some(160 << 20);
const SLICES: [Look; 3] = [Look::Z, Look::Y, Look::X];

/// Images as large as they were taken, each in a chunk of its own.
fn images(edge: u32, count: u32) -> SourceInfo {
    let mut info = source(UVec3::new(edge, edge, count), &ROUND);
    for level in &mut info.levels {
        let UVec3 { x, y, .. } = level.geometry.size;
        level.chunk = ChunkShape { x, y, z: 1, c: 1, t: 1 };
    }
    info
}

/// The tiles of a phone.
fn in_tiles(info: &SourceInfo, looks: &[Look], slices_bytes: Option<u64>) -> Simulation {
    let limits = Limits { slices_bytes, ..limits(160) };
    let mut sim = Simulation::new(info.clone(), looks, limits);
    let mut stage = stage(looks);
    stage.size = UVec2::new(585 * 4, 585);
    for viewport in &mut stage.viewports {
        viewport.x = 585.0 * f64::from(viewport.id);
        (viewport.width, viewport.height) = (585.0, 585.0);
    }
    sim.planner.set_stage(stage);
    sim.plan();
    sim
}

/// The level of every picture, and what is saved.
fn seen(sim: &Simulation) -> Vec<(u32, Option<Saving>)> {
    let details = sim.last.report.viewports.iter().map(|viewport| viewport.detail);
    details.map(|detail| (detail.level, detail.saving)).collect()
}

/// Those across x and y need the same images, which is no more than all that the file has. Its
/// chunks may be made for more channels and time points.
#[test]
fn slices_of_an_ordinary_scan_stay_exact() {
    for (count, channels, together) in [(300, 1, 1), (100, 3, 1), (300, 1, 4)] {
        let mut info = images(512, count);
        info.channels = vec![ChannelInfo::default(); channels];
        for level in &mut info.levels {
            (level.chunk.c, level.chunk.t) = (together, together);
        }
        assert_eq!(seen(&in_tiles(&info, &SLICES, PHONE)), [(0, None); 3]);
    }
}

#[test]
fn slices_across_a_large_stack_are_shown_coarser() {
    let sim = in_tiles(&images(1024, 300), &SLICES, PHONE);
    let saved = (1, Some(Saving::On));
    assert_eq!(seen(&sim), [(0, None), saved, saved]);
    // Memory is not the reason.
    assert!(sim.last.report.viewports.iter().all(|viewport| !viewport.detail.limited));
}

/// It uses the memory that is there, and does not count for the slice beside it.
#[test]
fn a_volume_is_never_coarser() {
    let info = images(512, 300);
    let looks = [Look::X, Look::Volume];
    let all = seen(&in_tiles(&info, &looks, None));
    assert_eq!(seen(&in_tiles(&info, &looks, PHONE)), all);
    let saved = seen(&in_tiles(&info, &looks, Some(1 << 20)));
    assert_eq!(saved, [(3, Some(Saving::On)), all[1]]);
}

/// In chunks as deep as they are wide, a slice across any axis costs the same.
#[test]
fn of_slices_that_need_as_much_the_last_one_is_shown_coarser() {
    let info = source(UVec3::splat(1024), &ROUND);
    let sim = in_tiles(&info, &SLICES, Some(350 << 20));
    assert_eq!(seen(&sim), [(0, None), (0, None), (1, Some(Saving::On))]);
}

/// It comes from the server together.
#[test]
fn what_shares_a_chunk_counts_whether_it_is_shown_or_not() {
    let seen_with = |channels, times| {
        let mut info = images(512, 300);
        info.channels = vec![ChannelInfo::default(); 3];
        info.times = 3;
        for level in &mut info.levels {
            (level.chunk.c, level.chunk.t) = (channels, times);
        }
        let mut sim = in_tiles(&info, &SLICES, PHONE);
        sim.set(|view| view.channels.truncate(1));
        sim.plan();
        seen(&sim)
    };
    let saved = (1, Some(Saving::On));
    assert_eq!(seen_with(1, 1), [(0, None); 3]);
    assert_eq!(seen_with(3, 1), [(0, None), saved, saved]);
    assert_eq!(seen_with(1, 3), [(0, None), saved, saved]);
}

/// The last chunk is smaller than the others.
#[test]
fn slices_that_stand_still_keep_their_level() {
    let mut info = source(UVec3::new(640, 640, 400), &ROUND);
    for level in &mut info.levels {
        level.chunk = ChunkShape { x: 256, y: 256, z: 64, c: 1, t: 1 };
    }
    let mut sim = in_tiles(&info, &SLICES, PHONE);
    let before = seen(&sim);
    assert_ne!(before, [(0, None); 3]);
    for y in (0..640).step_by(16) {
        sim.set(|view| view.focus.y = f64::from(y));
        sim.plan();
        assert_eq!(seen(&sim), before, "at {y}");
    }
}

/// Then they need a few megabytes, and not all images.
#[test]
fn slices_with_chunks_of_their_own_stay_exact() {
    let info = with_flat_chunks(images(1024, 300));
    assert_eq!(seen(&in_tiles(&info, &SLICES, PHONE)), [(0, None); 3]);
}

#[test]
fn a_view_that_asks_for_all_gets_all_and_the_report_says_that_there_is_something_to_save() {
    let mut sim = in_tiles(&images(1024, 300), &SLICES, PHONE);
    sim.set(|view| view.slice_detail = Detail::Full);
    sim.plan();
    let all = (0, Some(Saving::Off));
    assert_eq!(seen(&sim), [(0, None), all, all]);
}

#[test]
fn a_single_slice_is_never_coarser() {
    for look in SLICES {
        assert_eq!(seen(&in_tiles(&images(1024, 300), &[look], PHONE)), [(0, None)], "{look:?}");
    }
}

#[test]
fn a_computer_saves_nothing() {
    assert_eq!(seen(&in_tiles(&images(1024, 300), &SLICES, None)), [(0, None); 3]);
}

/// Whoever goes on gets boxes. They hold more slices than one, so they are more to load.
#[test]
fn going_through_slices_does_not_change_those_beside_them() {
    let flat = [1, 2, 4, 8].map(|edge| UVec3::new(edge, edge, 1));
    let info = computed(UVec3::new(2048, 2048, 300), &flat);
    let mut sim = in_tiles(&info, &SLICES, PHONE);
    sim.watch(5000.0, |_| 500.0, |_| {});
    let before = seen(&sim);
    for z in [140, 130, 120] {
        sim.scrub(z);
        let is_same = |sim: &Simulation| assert_eq!(seen(sim)[1..], before[1..], "at {z}");
        sim.watch(100.0, |_| f64::INFINITY, is_same);
    }
    let (after, bytes) = (seen(&sim), bytes(&info, &seen(&sim)));
    assert!(before[0].0 == 0 && after[0].0 > 0, "{before:?} {after:?}");
    assert!(Some(bytes) <= PHONE, "{bytes} bytes");
}

/// They are loaded ahead, as coarse as the slices that are seen.
#[test]
fn the_next_slices_are_as_coarse() {
    let mut sim = in_tiles(&source(UVec3::splat(1024), &ROUND), &SLICES, PHONE);
    assert_eq!(seen(&sim), [(1, Some(Saving::On)); 3]);
    let seen = usize::try_from((0..3).map(|i| sim.missing(i)).sum::<u32>()).unwrap();
    sim.settle();
    let finest = sim.places.values().map(|(_, key)| key.level).min();
    assert!(finest == Some(1) && sim.places.len() > 2 * seen, "{finest:?}");
}

/// The bytes in all chunks that these levels of the three slices need, at one time point.
fn bytes(info: &SourceInfo, seen: &[(u32, Option<Saving>)]) -> u64 {
    let mut chunks = BTreeSet::new();
    for (look, &(number, _)) in SLICES.into_iter().zip(seen) {
        let normal = look.normal();
        let level = info.levels[number as usize].cut_across(normal);
        let axis = normal.unwrap().index();
        let slice = level.geometry.from_base(info.initial_index.as_dvec3()).round().as_uvec3();
        let mut first = UVec3::ZERO;
        let mut end = level.chunks_touched(first, level.geometry.size);
        first[axis] = slice[axis] / level.chunk_size()[axis];
        end[axis] = first[axis] + 1;
        for z in first.z..end.z {
            for y in first.y..end.y {
                let size = level.chunk_size().to_array();
                chunks.extend((first.x..end.x).map(|x| (number, size, [x, y, z])));
            }
        }
    }
    let samples = chunks.into_iter().map(|(number, size, chunk)| {
        let first = UVec3::from(chunk) * UVec3::from(size);
        let end = (first + UVec3::from(size)).min(info.levels[number as usize].geometry.size);
        u64::from((end - first).element_product())
    });
    samples.sum::<u64>() * (info.voxel.size() * info.channels.len()) as u64
}

proptest! {
    /// What slices load together stays below the limit, unless all of them are as coarse as they
    /// can be. None is finer than its pixels ask for.
    #[test]
    fn slices_load_no_more_than_the_limit(
        edge in 65_u32..3000, count in 1_u32..1500, channels in 1_usize..4, times in 1_u32..4,
        mib in 1_u64..200, kind in 0..4, is_shared: bool,
    ) {
        let size = UVec3::new(edge, edge, count);
        let mut info = match kind {
            0 => source(size, &ROUND),
            // A slice of level 0 is less to load than one of any other level.
            1 => computed(size, &ROUND[..3]),
            2 => with_flat_chunks(images(edge, count)),
            _ => images(edge, count),
        };
        info.channels = vec![ChannelInfo::default(); channels];
        info.times = 3;
        for level in &mut info.levels {
            for chunk in level.across.iter_mut().flatten().chain([&mut level.chunk]) {
                (chunk.c, chunk.t) = (if is_shared { 2 } else { 1 }, times);
            }
        }
        let [asked, saved] =
            [None, Some(mib << 20)].map(|limit| seen(&in_tiles(&info, &SLICES, limit)));
        let is_coarsest = saved.iter().all(|(level, _)| *level as usize == info.levels.len() - 1);
        let bytes = bytes(&info, &saved) * u64::from(times);
        prop_assert!(bytes <= mib << 20 || is_coarsest, "{saved:?} of {asked:?}");
        for ((level, saving), (finest, _)) in saved.into_iter().zip(asked) {
            prop_assert!(level >= finest);
            prop_assert_eq!(saving, (level > finest).then_some(Saving::On));
        }
    }
}
