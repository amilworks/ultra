use std::{collections::BTreeSet, ops::Range};

use lens_core::{
    BrickShape, Space,
    glam::{DVec2, DVec3, UVec2, UVec3},
    view::{Gesture, Look, Projection, Slab, VolumeMode},
};
use proptest::prelude::*;

use super::{
    effort::{self, BLOCK, Effort},
    quality::LADDER,
    screen::{FRAME_MS, STILL_FRAME_MS},
    *,
};
use crate::{
    atlas::Atlas,
    cameras::{Cameras, Subject},
    frame::{AtlasSpec, Filter, PassKind, PlanePass, VolumePass},
    moments::Moment,
    scene::Scene,
    testing::{ROUND, look_at, source},
};

/// A pass with nothing in memory. Its viewport has the number of its look.
fn pass(look: Look, size: UVec2, shift: f64) -> Pass {
    pass_through(look, size, shift, 1, &ROUND)
}

/// A pass through several slices of a source with these levels.
fn pass_through(look: Look, size: UVec2, shift: f64, slices: u32, levels: &[UVec3]) -> Pass {
    let mut info = source(UVec3::splat(512), levels);
    info.space = Space::from_spacing(DVec3::ONE, None);
    let (mut view, mut stage) = look_at(&info, &[look]);
    view.volume.mode = VolumeMode::Maximum;
    view.slab = Slab::of(slices, Projection::Maximum);
    stage.size = size;
    stage.viewports[0].id = look as u32;
    stage.viewports[0].width = f64::from(size.x);
    stage.viewports[0].height = f64::from(size.y);
    let subject = Subject { info: &info, view: &view, stage: &stage };
    let mut cameras = Cameras::default();
    cameras.meet(subject);
    cameras.gesture(subject, look as u32, Gesture::Pan { dx: shift, dy: 0.0 });
    let camera = cameras.eye(stage.viewports[0].look).unwrap().camera;
    let moment = Moment::of(&info, &view);
    let share = (BrickShape::CUBE, 1 << 20);
    let atlas = Atlas::new(AtlasSpec { pages: UVec3::ONE, voxel: info.voxel });
    let levels: Vec<u32> = (0..).take(levels.len()).collect();
    Scene::new(subject, &stage.viewports[0], camera, moment, share)
        .unwrap()
        .pass(&atlas, &levels[..1])
}

fn volume(pass: &Pass) -> &VolumePass {
    match &pass.kind {
        PassKind::Volume(volume) => volume,
        PassKind::Plane(_) => panic!("not a volume"),
    }
}

fn plane(pass: &Pass) -> &PlanePass {
    match &pass.kind {
        PassKind::Plane(plane) => plane,
        PassKind::Volume(_) => panic!("not a slice"),
    }
}

/// A GPU that needs time for every sample it reads.
#[derive(Clone)]
struct Gpu {
    /// Milliseconds for the exact picture of a volume, and for that of a slice.
    volume_ms: f64,
    slice_ms: f64,
    /// How much faster its own filter is.
    filter: f64,
    /// The part of a volume's picture, from its upper to its lower edge, in which there is
    /// nothing. It takes next to no time.
    empty: Range<f64>,
    /// What a round takes at least, one after the other, because the GPU saves power when it
    /// has little to do.
    least_ms: &'static [f64],
    /// Milliseconds between two changes of what it should show.
    changes_every: f64,
    /// Something moves for so many milliseconds, then nothing for as many.
    moves_for: f64,
    /// The browser looks every so many milliseconds for what is finished.
    looks_every: f64,
    /// How long its reports are on their way.
    late_ms: f64,
    /// When every stroke takes longer, because it works for somebody else, and how much.
    busy: Range<f64>,
    busy_ms: f64,
    /// What the first stroke with each of the programs for volumes takes besides.
    compile_ms: f64,
    /// Milliseconds until the screen shows the next frame.
    refresh_ms: f64,
    /// It works on so many blocks of 32 × 32 pixels at once, and takes as long for a single one.
    blocks: f64,
    /// Milliseconds for the longest ray of the exact picture, which every piece takes besides.
    ray_ms: f64,
    /// The processor draws. It computes the rows of a block at once, and fewer take as long.
    is_software: bool,
}

const SMALL: UVec2 = UVec2::new(300, 240);

const GPU: Gpu = Gpu {
    volume_ms: 400.0,
    slice_ms: 1.0,
    filter: 5.0,
    empty: 0.0..0.0,
    least_ms: &[0.0],
    changes_every: 16.0,
    moves_for: f64::INFINITY,
    looks_every: 0.01,
    late_ms: 0.0,
    busy: 0.0..0.0,
    busy_ms: 25.0,
    compile_ms: 0.0,
    refresh_ms: 16.0,
    blocks: 1.0,
    ray_ms: 0.0,
    is_software: false,
};

/// A stroke, and when it was drawn.
struct Drawn {
    at: f64,
    viewport: u32,
    stroke: Stroke,
    ms: f64,
}

impl Gpu {
    fn time_of(&self, stroke: &Stroke, drawn: &Pass, whole: &Pass) -> f64 {
        let samples = |pass: &Pass, rect: Rect, empty: &Range<f64>| -> f64 {
            let per_ray = |x: u32, y: u32| match &pass.kind {
                PassKind::Plane(_) => 1.0,
                PassKind::Volume(volume) => {
                    let rays = f64::from(volume.rays_per_pixel).powi(2);
                    let at = DVec2::new(f64::from(x) + 0.5, f64::from(y) + 0.5);
                    effort::length(volume, at) / f64::from(volume.plane_distance) * rays
                }
            };
            let (min, max) = (rect.min, rect.min + rect.size);
            let step = (rect.size.x / 40).max(1);
            let columns = || (min.x..max.x).step_by(step as usize);
            let row = |y| {
                let is_empty = empty.contains(&(f64::from(y) / f64::from(pass.rect.size.y)));
                let part = if is_empty { 0.01 } else { 1.0 };
                part * columns().map(|x| per_ray(x, y)).sum::<f64>()
            };
            (min.y..max.y).map(row).sum::<f64>() * f64::from(rect.size.x)
                / num::count(columns().count() as u64)
        };
        let (exact_ms, filter) = match whole.kind {
            PassKind::Plane(_) => (self.slice_ms, 1.0),
            PassKind::Volume(_) => (self.volume_ms, self.filter),
        };
        let exact = Quality::EXACT.apply(whole);
        let all = samples(&exact, exact.rect, &(0.0..0.0));
        let (quality, rects) = match stroke {
            Stroke::Whole(quality) => (*quality, std::slice::from_ref(&drawn.rect)),
            Stroke::Piece { quality, rects, .. } => (*quality, &rects[..]),
        };
        assert_eq!(drawn, &quality.apply(whole));
        let filter = if quality.is_preview { filter } else { 1.0 };
        let mut work = 0.0;
        let mut blocks = BTreeMap::<_, f64>::new();
        for rect in rects {
            let end = rect.min + rect.size;
            // Not one by one if it makes no difference.
            let block = UVec2::new(if self.blocks > 1.0 { BLOCK } else { u32::MAX }, BLOCK);
            let (first, last) = (rect.min / block, (end - 1) / block);
            for y in first.y..=last.y {
                for x in first.x..=last.x {
                    let place = UVec2::new(x, y);
                    let min = rect.min.max(place * block);
                    let size = (place * block).saturating_add(block).min(end) - min;
                    let waste = if self.is_software { BLOCK / size.y } else { 1 };
                    let more = samples(drawn, Rect { min, size }, &self.empty) * f64::from(waste);
                    work += more;
                    *blocks.entry((x, y)).or_default() += more;
                }
            }
        }
        let longest = blocks.values().copied().fold(0.0, f64::max);
        let work = f64::max(work, longest * self.blocks);
        let ray_ms = match whole.kind {
            PassKind::Plane(_) => 0.0,
            PassKind::Volume(_) => self.ray_ms / f64::from(quality.stride) / filter,
        };
        ray_ms + exact_ms * work / all / filter
    }

    /// Paces viewports of this size that change until `moving_ms` and then rest. In the end the
    /// GPU has finished everything it was given.
    fn run(
        &self,
        size: UVec2,
        looks: &[Look],
        moving_ms: f64,
        total_ms: f64,
    ) -> (Pacing, Vec<Drawn>) {
        let mut pacing = Pacing::new(self.is_software);
        let mut strokes = Vec::new();
        let mut least = self.least_ms.iter().cycle();
        let mut running: Vec<(RoundId, f64, f64)> = Vec::new();
        let (mut now, mut free) = (0.0_f64, 0.0_f64);
        let look_at = |shift: f64| looks.iter().map(|look| pass(*look, size, shift)).collect();
        let mut whole: Vec<Pass> = look_at(0.0);
        let mut compiled = BTreeSet::new();
        while now < total_ms {
            if now < moving_ms && now % (2.0 * self.moves_for) < self.moves_for {
                whole = look_at((now / self.changes_every).floor() / 6.0);
                pacing.want(&whole, now);
            }
            let seen = |ms: f64| ((ms / self.looks_every).floor() + 1.0) * self.looks_every;
            running.retain(|(id, begin, end)| {
                let is_seen = seen(*end) + self.late_ms <= now;
                if is_seen {
                    pacing.measured(*id, seen(*end) - seen(*begin));
                }
                !is_seen
            });
            if let Some((id, round)) = pacing.next(now, |_| true) {
                let begin = free.max(now);
                free = begin;
                for (stroke, drawn) in round {
                    let whole = whole.iter().find(|pass| pass.id == drawn.id).unwrap();
                    let mut ms = self.time_of(&stroke, &drawn, whole);
                    if self.busy.contains(&now) {
                        ms += self.busy_ms;
                    }
                    let (Stroke::Whole(quality) | Stroke::Piece { quality, .. }) = &stroke;
                    if compiled.insert((drawn.id, quality.is_preview)) {
                        ms += self.compile_ms;
                    }
                    free += ms;
                    strokes.push(Drawn { at: now, viewport: drawn.id, stroke, ms });
                }
                free = free.max(begin + least.next().unwrap());
                running.push((id, begin, free));
            }
            now += self.refresh_ms;
        }
        for (id, begin, end) in running {
            pacing.measured(id, end - begin);
        }
        (pacing, strokes)
    }
}

/// The resolution of the pictures of a viewport in a stretch of time.
fn resolutions(strokes: &[Drawn], look: Look, times: Range<f64>) -> Vec<f64> {
    strokes
        .iter()
        .filter(|drawn| drawn.viewport == look as u32 && times.contains(&drawn.at))
        .filter_map(|drawn| match drawn.stroke {
            Stroke::Whole(quality) => Some(quality.resolution),
            Stroke::Piece { .. } => None,
        })
        .collect()
}

/// Milliseconds that the GPU worked for each part of a better picture.
fn parts(strokes: &[Drawn]) -> Vec<f64> {
    let is_piece = |drawn: &&Drawn| matches!(drawn.stroke, Stroke::Piece { .. });
    let pieces: Vec<&Drawn> = strokes.iter().filter(is_piece).collect();
    let is_same_round = |a: &&Drawn, b: &&Drawn| b.at - a.at < 1e-6;
    pieces.chunk_by(is_same_round).map(|part| part.iter().map(|drawn| drawn.ms).sum()).collect()
}

#[test]
fn a_fast_gpu_always_draws_the_exact_picture() {
    let (pacing, strokes) = GPU.run(SMALL, &[Look::Z], 800.0, 900.0);
    assert!(pacing.is_exact(Look::Z as u32));
    assert!(strokes.len() > 20);
    for drawn in strokes {
        assert_eq!(drawn.stroke, Stroke::Whole(Quality::EXACT));
    }
}

#[test]
fn a_slow_gpu_keeps_up_while_moving_and_finishes_at_rest() {
    // The exact filter may be much more expensive than expected, or as cheap as the other.
    for filter in [1.0, 5.0, 12.0] {
        let gpu = Gpu { filter, ..GPU };
        let (pacing, strokes) = gpu.run(SMALL, &[Look::Volume], 1000.0, 3500.0);
        assert!(pacing.is_exact(Look::Volume as u32));
        let mut too_long = 0;
        for Drawn { at, stroke, ms, .. } in &strokes {
            if (100.0..1000.0).contains(at) {
                assert!(matches!(stroke, Stroke::Whole(_)));
                assert!(*ms <= MOST_MS * 1.5, "{ms} ms at {at}");
                too_long += u32::from(*ms > MOST_MS);
            }
        }
        // Something better has been tried three times, for as long as two rounds take.
        assert!(too_long <= 10, "{too_long} of 56, filter {filter}");
        let pieces: Vec<_> = strokes
            .iter()
            .filter_map(|drawn| match &drawn.stroke {
                Stroke::Piece { quality: Quality::EXACT, rects, first, last } => {
                    Some((rects, *first, *last, drawn.ms))
                }
                _ => None,
            })
            .collect();
        assert!(pieces[0].1 && pieces.last().unwrap().2);
        assert_eq!(pieces.iter().filter(|p| p.1).count(), 1);
        let pixels = pieces.iter().flat_map(|(rects, ..)| *rects);
        let pixels: u32 = pixels.map(|rect| rect.size.element_product()).sum();
        assert_eq!(pixels, SMALL.element_product());
        let parts = parts(&strokes);
        assert!(parts.iter().all(|ms| *ms <= STILL_FRAME_MS * 1.75), "filter {filter}: {parts:?}");
        assert!(parts.len() < 90, "{} parts for 400 ms, filter {filter}", parts.len());
    }
}

#[test]
fn previews_keep_up_on_every_screen() {
    for refresh_ms in [1000.0 / 60.0, 1000.0 / 120.0] {
        let gpu = Gpu { volume_ms: 100.0, refresh_ms, changes_every: refresh_ms, ..GPU };
        let (_, strokes) = gpu.run(UVec2::new(1400, 900), &[Look::Volume], 3000.0, 3000.0);
        let later: Vec<f64> =
            strokes.iter().filter(|drawn| drawn.at >= 1000.0).map(|drawn| drawn.ms).collect();
        let count = num::count(later.len() as u64);
        assert!(count > 0.98 * 2.0 * 60.0, "{count} pictures in two seconds");
        assert!(later.iter().all(|ms| *ms < 1000.0 / 60.0), "{refresh_ms} ms: {later:?}");
        let mean = later.iter().sum::<f64>() / count;
        assert!(mean > FRAME_MS / 2.0, "only {mean} ms are used");
    }
}

/// A crosshair is moved, and with it the slices, while the volume gets its exact picture.
#[test]
fn a_picture_at_rest_does_not_disturb_one_that_moves() {
    let refresh_ms = 1000.0 / 120.0;
    // Every piece may take longer than expected, because of its longest ray.
    for (ray_ms, longest) in [(0.0, refresh_ms), (6.0, MOST_MS)] {
        let gpu = Gpu { ray_ms, ..GPU };
        let mut pacing = Pacing::default();
        let volume = pass(Look::Volume, UVec2::new(1400, 900), 0.0);
        let mut pieces = 0;
        for step in 0..600_u32 {
            let now = f64::from(step) * refresh_ms;
            let slice = pass(Look::Z, SMALL, f64::from(step) / 10.0);
            pacing.want(&[slice, volume.clone()], now);
            let Some((id, strokes)) = pacing.next(now, |_| true) else { continue };
            let ms: f64 = strokes
                .iter()
                .map(|(stroke, drawn)| {
                    gpu.time_of(stroke, drawn, if drawn.id == volume.id { &volume } else { drawn })
                })
                .sum();
            assert!(ms < longest, "{ms} ms for {strokes:?}");
            let is_slice = |drawn: &Pass| drawn.id == Look::Z as u32;
            let slices: Vec<&Stroke> =
                strokes.iter().filter(|(_, drawn)| is_slice(drawn)).map(|(s, _)| s).collect();
            assert_eq!(slices, [&Stroke::Whole(Quality::EXACT)]);
            pieces +=
                u32::from(strokes.iter().any(|(stroke, _)| matches!(stroke, Stroke::Piece { .. })));
            pacing.measured(id, ms);
        }
        assert!(pieces > 50 && pacing.is_exact(volume.id), "{pieces} pieces, a ray {ray_ms} ms");
    }
}

/// Every picture that is shown after `from`, and when it is complete.
fn pictures(strokes: &[Drawn], from: f64) -> Vec<(f64, Quality)> {
    let shown = strokes.iter().filter_map(|drawn| match drawn.stroke {
        Stroke::Whole(quality) | Stroke::Piece { quality, last: true, .. } => {
            Some((drawn.at + drawn.ms, quality))
        }
        Stroke::Piece { .. } => None,
    });
    shown.filter(|(at, _)| *at >= from).collect()
}

#[test]
fn a_weak_gpu_shows_a_good_picture_long_before_the_exact_one() {
    for volume_ms in [2000.0, 8000.0, 40_000.0] {
        let gpu = Gpu { volume_ms, ..GPU };
        // It works for a part of every refresh.
        let exact_ms = volume_ms * 16.0 / STILL_FRAME_MS;
        let (pacing, strokes) =
            gpu.run(UVec2::new(1400, 900), &[Look::Volume], 200.0, 1.5 * exact_ms);
        assert!(pacing.is_exact(Look::Volume as u32), "{volume_ms} ms");
        let seen = pictures(&strokes, 200.0);
        let when = |is_seen: &dyn Fn(&Quality) -> bool| {
            seen.iter().find(|(_, quality)| is_seen(quality)).unwrap().0
        };
        let (good, exact) = (when(&|q| q.resolution >= 0.4), when(&|q| *q == Quality::EXACT));
        assert!(good < 200.0 + 750.0 + exact_ms / 30.0, "{volume_ms} ms: {seen:?}");
        assert!(exact < 200.0 + 1.15 * exact_ms, "{volume_ms} ms: {seen:?}");
        let works: Vec<f64> =
            seen.iter().map(|(_, q)| q.resolution.powi(2) / f64::from(q.stride)).collect();
        assert!(works.is_sorted() && seen.len() < 6, "{volume_ms} ms: {seen:?}");
    }
}

#[test]
fn every_picture_at_rest_is_worth_its_time() {
    let pass = pass(Look::Volume, UVec2::new(1400, 900), 0.0);
    // `filter`: how much longer a sample takes with the GPU's own filter than without it.
    let pictures = |exact_ms: f64, filter: f64| -> Vec<f64> {
        let each = exact_ms / Quality::EXACT.work(&pass);
        let costs = Costs::uniform(filter * each, each);
        let room = Room { good: FRAME_MS, most: FRAME_MS, is_behind: false, is_shared: false };
        let mut shown = Rung::default().choose(&pass, room, &costs);
        let next = || {
            let is_rough = shown.filter(|quality| *quality != Quality::EXACT);
            shown = is_rough.map(|quality| progress::better(quality, &pass, &costs));
            shown.map(|quality| quality.resolution / f64::from(quality.stride))
        };
        std::iter::from_fn(next).collect()
    };
    assert_eq!(pictures(300.0, 1.0), [1.0]);
    assert_eq!(pictures(3000.0, 1.0), [0.5, 1.0]);
    assert_eq!(pictures(10_000.0, 1.0), [0.25, 0.5, 1.0]);
    // Without a graphics card its filter is slow too.
    assert_eq!(pictures(10_000.0, 3.0), [0.19, 1.0]);
}

#[test]
fn a_gpu_that_needs_a_moment_goes_straight_to_the_exact_picture() {
    for volume_ms in [30.0, 100.0, 300.0] {
        let gpu = Gpu { volume_ms, ..GPU };
        let (_, strokes) = gpu.run(SMALL, &[Look::Volume], 500.0, 1200.0);
        let seen = pictures(&strokes, 520.0);
        assert_eq!(seen.len(), 1, "{volume_ms} ms: {seen:?}");
        assert_eq!(seen[0].1, Quality::EXACT);
    }
}

#[test]
fn slices_stay_sharp_next_to_a_volume() {
    for looks_every in [0.01, 1.0, 4.0] {
        let gpu = Gpu { slice_ms: 0.1, looks_every, ..GPU };
        let (_, strokes) =
            gpu.run(SMALL, &[Look::X, Look::Y, Look::Z, Look::Volume], 3000.0, 3000.0);
        for look in [Look::X, Look::Y, Look::Z] {
            let seen = resolutions(&strokes, look, 0.0..3000.0);
            assert!(seen.len() > 100 && seen.iter().all(|n| *n >= 1.0), "{look:?}: {seen:?}");
        }
        // What they leave is used.
        let later = strokes.iter().filter(|drawn| drawn.at > 1000.0);
        let times: Vec<f64> =
            later.filter(|drawn| drawn.viewport == Look::Volume as u32).map(|d| d.ms).collect();
        let mean = times.iter().sum::<f64>() / num::count(times.len() as u64);
        assert!((MOST_MS / 2.0..MOST_MS).contains(&mean), "{mean} ms");
    }
}

/// A GPU with little to do lowers its clock, and then takes as long for a tenth of the work.
#[test]
fn quality_rises_although_little_work_takes_long_too() {
    // Milliseconds that Chromium reported on an M4 Max for four viewports, when something
    // changed 10, 17, 30, 60 and 120 times a second. They were the same for a sixth of the work.
    const TEN: &[f64] = &[
        17.0, 15.8, 7.9, 9.0, 11.6, 15.1, 7.1, 8.6, 11.3, 13.6, 8.0, 9.3, 10.1, 13.3, 9.7, 11.9,
        14.7, 13.9, 7.7, 9.5, 12.9, 12.6, 14.8, 8.1, 9.3, 9.6, 12.1, 12.8, 14.4, 15.4, 6.7, 7.0,
        8.7, 12.1, 11.8, 6.6, 6.9, 11.1, 12.8, 7.7, 8.2, 9.7, 12.3, 13.2, 11.9, 14.9, 8.0, 8.5,
        11.2, 14.0, 7.8, 8.4, 9.4, 14.1, 13.8, 14.3, 7.7, 8.5, 10.3, 13.7,
    ];
    const SEVENTEEN: &[f64] = &[
        17.6, 8.1, 8.5, 9.9, 11.9, 15.8, 8.4, 8.8, 12.0, 11.3, 9.2, 9.5, 8.7, 13.3, 11.2, 11.2,
        9.7, 13.7, 14.0, 12.7, 12.4, 13.5, 13.5, 8.1, 7.4, 8.0, 7.4, 10.7, 8.8, 9.7, 10.8, 20.2,
        15.4, 9.9, 9.1, 10.5, 9.4, 9.4, 9.4, 11.6, 11.4, 12.6, 15.0, 16.3, 11.9, 11.7, 8.2, 9.5,
        8.4, 9.7, 9.9, 12.0, 10.3, 11.4, 11.2, 12.6, 12.3, 12.0, 10.3, 10.8,
    ];
    const THIRTY: &[f64] = &[
        13.5, 7.7, 7.1, 7.7, 7.3, 7.4, 7.3, 9.4, 15.8, 15.6, 10.4, 10.0, 9.2, 8.9, 10.4, 9.6, 7.5,
        8.9, 11.8, 12.1, 9.9, 9.1, 9.7, 9.6, 9.9, 10.7, 11.3, 12.9, 15.9, 17.2, 15.0, 11.2, 11.1,
        9.8, 8.8, 8.7, 8.6, 8.3, 9.3, 8.8, 8.5, 9.2, 10.3, 9.2, 11.7, 13.0, 17.9, 13.6, 8.9, 7.8,
        8.2, 7.9, 6.3, 8.1, 7.6, 7.7, 11.7, 11.5, 10.9, 9.7,
    ];
    const SIXTY: &[f64] = &[9.6, 8.5, 9.9, 9.0, 10.1, 10.7, 10.8, 9.4, 10.3, 9.3, 8.5, 10.9, 9.2];
    const HUNDRED: &[f64] = &[8.2, 7.1, 8.5, 8.3, 7.7, 6.5, 9.1, 6.7, 7.9, 9.6, 6.9, 8.1, 7.6];
    let size = UVec2::new(1400, 900);
    let looks = [Look::X, Look::Y, Look::Z, Look::Volume];
    // The screen showed 120 frames per second.
    for (refresh_ms, changes_every, least_ms) in [
        (16.0, 16.0, &[8.0][..]),
        (8.0, 96.0, TEN),
        (8.0, 64.0, SEVENTEEN),
        (8.0, 32.0, THIRTY),
        (8.0, 16.0, SIXTY),
        (8.0, 8.0, HUNDRED),
    ] {
        for (volume_ms, looks_every) in [(24.0, 0.01), (24.0, 4.0), (6.0, 0.01), (50.0, 1.0)] {
            let gpu = Gpu {
                volume_ms,
                slice_ms: 0.1,
                least_ms,
                changes_every,
                looks_every,
                refresh_ms,
                ..GPU
            };
            // A hundred pictures.
            let end = changes_every * 100.0;
            let (_, strokes) = gpu.run(size, &looks, end, end);
            let name = format!("{volume_ms} ms, every {changes_every} ms");
            let seen = resolutions(&strokes, Look::Volume, end * 0.6..end);
            assert!(seen.len() > 35 && seen.iter().all(|n| *n >= 1.0), "{name}: {seen:?}");
            for look in [Look::X, Look::Y, Look::Z] {
                let seen = resolutions(&strokes, look, 0.0..end);
                assert!(seen.iter().all(|n| *n >= 1.0), "{name}, {look:?}: {seen:?}");
            }
        }
    }
}

/// If pieces shrank whenever the clock is low, the exact picture would take 240 of them.
#[test]
fn pieces_stay_large_although_small_ones_take_as_long() {
    let looks = [Look::X, Look::Y, Look::Z, Look::Volume];
    for least_ms in [
        &[0.0][..],
        &[8.0],
        &[13.0],
        &[9.0, 6.0, 14.0, 8.0, 11.0, 7.0, 12.0],
        &[12.0, 7.0, 17.0, 9.0, 8.0, 15.0, 7.0],
    ] {
        // What is known about the GPU before helps to begin with pieces that suit it.
        for (volume_ms, moving_ms, most) in
            [(100.0, 1000.0, 12), (400.0, 1000.0, 36), (100.0, 200.0, 28), (400.0, 200.0, 50)]
        {
            let gpu = Gpu { volume_ms, slice_ms: 0.1, least_ms, ..GPU };
            let (pacing, strokes) = gpu.run(UVec2::new(1400, 900), &looks, moving_ms, 3000.0);
            let name = format!("{volume_ms} ms, at least {least_ms:?}, moving {moving_ms} ms");
            assert!(pacing.is_exact(Look::Volume as u32), "{name}");
            let parts = parts(&strokes);
            assert!(parts.len() < most, "{name}: {} parts", parts.len());
            // Half of the time is for what a round carries, and sometimes half as much again is
            // tried.
            let usual = least_ms.iter().sum::<f64>() / num::count(least_ms.len() as u64);
            let limit = SLOW_MS.max(3.0 * usual);
            let too_long = parts.iter().filter(|ms| **ms > limit).count();
            assert!(too_long < 2, "{name}: {parts:.0?}");
        }
    }
    // But only now and then.
    for volume_ms in [1000.0, 4000.0] {
        let gpu = Gpu { volume_ms, ..GPU };
        let (_, strokes) = gpu.run(UVec2::new(1400, 900), &[Look::Volume], 200.0, 2.0 * volume_ms);
        let parts = parts(&strokes);
        let too_long = parts.iter().filter(|ms| **ms > MOST_MS * 1.1).count();
        assert!(too_long * 4 < parts.len(), "{volume_ms} ms, {too_long}: {parts:.0?}");
    }
}

/// A GPU works on many blocks at once. Every piece has to give all of them something to do.
#[test]
fn all_of_a_gpu_works_on_a_piece() {
    let size = UVec2::new(1400, 900);
    // In the middle, 8 rows of a single block take 0.08 of the time of the whole picture.
    for (blocks, volume_ms, most) in [
        (64.0, 100.0, 1.2),
        (64.0, 400.0, 1.8),
        (64.0, 1000.0, 2.3),
        (16.0, 400.0, 1.1),
        (16.0, 1000.0, 1.6),
    ] {
        let gpu = Gpu { volume_ms, blocks, ..GPU };
        let (pacing, strokes) = gpu.run(size, &[Look::Volume], 200.0, 10_000.0);
        let name = format!("{blocks} blocks, {volume_ms} ms");
        assert!(pacing.is_exact(Look::Volume as u32), "{name}");
        let parts = parts(&strokes);
        let all: f64 = parts.iter().sum();
        assert!(all < most * volume_ms, "{name}: {all} ms, {parts:.0?}");
        let longest = SLOW_MS + 3.0 * 0.08 * volume_ms * blocks / 64.0;
        assert!(parts.iter().all(|ms| *ms < longest), "{name}: {parts:.0?}");
    }
}

/// Without a graphics card, 8 rows of a block take as long as all of them.
#[test]
fn a_gpu_gets_a_few_rows_of_a_block_and_a_processor_all() {
    let rows = |pass: &Pass, is_software| {
        Effort::of(pass, 0.1, is_software).piece(UVec2::ZERO, 0.1).rects[0].size.y
    };
    let volume = pass(Look::Volume, UVec2::new(1400, 900), 0.0);
    assert_eq!((rows(&volume, false), rows(&volume, true)), (8, BLOCK));
    // Several rays per pixel have rows of their own.
    let mut fine = volume;
    let PassKind::Volume(rays) = &mut fine.kind else { panic!("not a volume") };
    rays.rays_per_pixel = 2;
    assert_eq!(rows(&fine, false), BLOCK);
    assert_eq!(rows(&pass(Look::Z, UVec2::new(640, 480), 0.0), false), BLOCK);
}

/// The longest ray may take longer than a frame all alone. Small pieces would never end then.
#[test]
fn pieces_are_worth_their_longest_ray() {
    let size = UVec2::new(1400, 900);
    for ray_ms in [2.0, 6.0, 12.0, 40.0, 100.0] {
        for volume_ms in [100.0, 400.0, 1000.0, 4000.0] {
            let gpu = Gpu { volume_ms, ray_ms, ..GPU };
            let (pacing, strokes) = gpu.run(size, &[Look::Volume], 200.0, 40_000.0);
            let name = format!("{volume_ms} ms, a ray {ray_ms}");
            assert!(pacing.is_exact(Look::Volume as u32), "{name}");
            let parts = parts(&strokes);
            let all: f64 = parts.iter().sum();
            // At least half of the time is for the rest, once the size that suits has been found.
            let most = 2.5 * volume_ms + 18.0 * ray_ms;
            assert!(all < most, "{name}: {all} ms, {parts:.0?}");
            // Sometimes half as much again is tried, but nobody waits twice as long because of
            // a ray that takes very long anyway.
            let longest = f64::max(30.0, ray_ms + 3.0 * f64::min(ray_ms, 50.0));
            assert!(parts.iter().all(|ms| *ms < longest), "{name}: {parts:.0?}");
        }
    }
}

/// Without a graphics card, processors share the rows of a piece. With only a few of them, most
/// processors would have nothing to do, and every piece would seem to be too much.
#[test]
fn pieces_suit_a_renderer_that_works_on_many_rows() {
    for volume_ms in [600.0, 3000.0] {
        let gpu = Gpu { volume_ms, filter: 2.0, is_software: true, ..GPU };
        let ideal_ms = volume_ms * 16.0 / STILL_FRAME_MS;
        let size = UVec2::new(1920, 1080);
        let (pacing, strokes) = gpu.run(size, &[Look::Volume], 200.0, 2.0 * ideal_ms);
        assert!(pacing.is_exact(Look::Volume as u32), "{volume_ms} ms");
        let (at, _) = *pictures(&strokes, 200.0).last().unwrap();
        assert!(at < 400.0 + 1.3 * ideal_ms, "{at} ms instead of {ideal_ms}");
        let parts = parts(&strokes);
        assert!(parts.iter().all(|ms| *ms < SLOW_MS), "{parts:?}");
    }
}

/// Rays through empty space take no time, and the next ones may take long.
#[test]
fn empty_space_says_nothing_about_the_rest() {
    let size = UVec2::new(1400, 900);
    for (volume_ms, moves_for) in [(1000.0, 2000.0), (4000.0, 6000.0)] {
        for empty in [0.0..0.5, 0.5..1.0, 0.3..0.6] {
            let name = format!("{volume_ms} ms, nothing in {empty:?}");
            let gpu = Gpu { volume_ms, moves_for, empty, ..GPU };
            let end = 6.0 * moves_for;
            let (_, strokes) = gpu.run(size, &[Look::Volume], end, end);
            let exact = pictures(&strokes, 0.0).into_iter().filter(|(_, q)| *q == Quality::EXACT);
            assert_eq!(exact.count(), 3, "{name}");
            let parts = parts(&strokes);
            assert!(parts.iter().all(|ms| *ms < 150.0), "{name}: {parts:.0?}");
        }
    }
}

/// The exact picture begins before the last report about the better preview comes.
#[test]
fn late_reports_count_for_the_right_picture() {
    let (size, quality) = (UVec2::new(1400, 900), LADDER[6]);
    let volume = pass(Look::Volume, size, 0.0);
    let run = |gpu: &Gpu| {
        let (pacing, mut strokes) = gpu.run(size, &[Look::Volume], 200.0, 1200.0);
        strokes.retain(|drawn| {
            matches!(drawn.stroke, Stroke::Piece { quality: Quality::EXACT, first: false, .. })
        });
        assert!(strokes.len() > 4, "{} pieces of the exact picture", strokes.len());
        (pacing, parts(&strokes))
    };
    for volume_ms in [1000.0, 4000.0] {
        let gpu = Gpu { volume_ms, filter: 2.0, empty: 0.3..0.6, late_ms: 20.0, ..GPU };
        let ms = gpu.time_of(&Stroke::Whole(quality), &quality.apply(&volume), &volume);
        let known = run(&gpu).0.costs.worse(Work::of(quality, &volume));
        assert!((0.9..1.1).contains(&(known / ms)), "{known} ms instead of {ms}");
    }
    // The same number of samples takes many times longer with the exact filter.
    let gpu = Gpu { volume_ms: 4000.0, filter: 12.0, late_ms: 20.0, ..GPU };
    let parts = run(&gpu).1;
    assert!(parts.iter().all(|ms| *ms < SLOW_MS), "{parts:.0?}");
}

/// Somebody makes the volume more opaque, and the last exact picture showed next to nothing.
#[test]
fn a_picture_of_little_says_nothing_about_one_of_much() {
    let mut pacing = Pacing::default();
    let mut now = 0.0;
    let mut draw = |empty: Range<f64>, shift: f64| -> Vec<f64> {
        let gpu = Gpu { volume_ms: 4000.0, empty, ..GPU };
        let mut parts = Vec::new();
        for step in 0.. {
            // It moves for ten frames.
            let shift = shift + f64::from(step.min(10));
            let volume = pass(Look::Volume, UVec2::new(1400, 900), shift);
            pacing.want(std::slice::from_ref(&volume), now);
            if let Some((id, strokes)) = pacing.next(now, |_| true) {
                let times = strokes.iter().map(|(stroke, pass)| gpu.time_of(stroke, pass, &volume));
                let ms = times.sum();
                pacing.measured(id, ms);
                parts.extend(matches!(strokes[0].0, Stroke::Piece { .. }).then_some(ms));
            }
            if pacing.is_exact(volume.id) {
                break;
            }
            now += 16.0;
        }
        parts
    };
    draw(0.0..1.0, 0.0);
    let parts = draw(0.0..0.0, 100.0);
    // Previews only tell roughly what the first piece takes.
    assert!(parts[0] < 100.0 && parts[1..].iter().all(|ms| *ms < SLOW_MS), "{parts:.0?}");
}

/// What previews tell about the exact picture is a guess, but the picture before tells it well.
#[test]
fn a_known_gpu_gets_whole_rounds_at_once() {
    let gpu = Gpu { volume_ms: 100.0, moves_for: 500.0, ..GPU };
    let (_, strokes) = gpu.run(UVec2::new(1400, 900), &[Look::Volume], 10_000.0, 10_000.0);
    let first: Vec<(f64, f64)> = strokes
        .iter()
        .filter(|drawn| matches!(drawn.stroke, Stroke::Piece { first: true, .. }))
        .map(|drawn| (drawn.at, drawn.ms))
        .collect();
    assert_eq!(first.len(), 10);
    assert!(first[0].1 < STILL_FRAME_MS / 2.0, "{first:?}");
    assert!(first[1..].iter().all(|(_, ms)| *ms > STILL_FRAME_MS * 0.8), "{first:?}");
    // Nine more pictures of 100 ms. The last round of each has little left to do.
    let later: Vec<Drawn> = strokes.into_iter().filter(|drawn| drawn.at >= 1000.0).collect();
    let later = parts(&later);
    assert!(later.len() <= 9 * 9, "{} rounds: {later:?}", later.len());
}

/// A slice that changes with every frame may need all the time there is.
#[test]
fn a_picture_gets_on_even_if_nothing_is_left_for_it() {
    let volume = pass(Look::Volume, UVec2::new(1400, 900), 0.0);
    for (slice_ms, most) in [(2.0, 160), (5.0, 1000), (7.0, 700)] {
        let gpu = Gpu { slice_ms, ..GPU };
        let mut pacing = Pacing::default();
        let mut step = 0_u32;
        while !pacing.is_exact(volume.id) {
            let now = f64::from(step) * 1000.0 / 120.0;
            let slice = pass(Look::Z, SMALL, f64::from(step) / 10.0);
            pacing.want(&[slice.clone(), volume.clone()], now);
            let (id, strokes) = pacing.next(now, |_| true).unwrap();
            let ms = |(stroke, drawn): &(Stroke, Pass)| {
                gpu.time_of(stroke, drawn, if drawn.id == volume.id { &volume } else { &slice })
            };
            pacing.measured(id, strokes.iter().map(ms).sum());
            step += 1;
            assert!(step < most, "a slice takes {slice_ms} ms, and still not complete");
        }
        // The pieces beside them do not change what is known about slices.
        let known = pacing.costs.better(Work::of(Quality::EXACT, &pass(Look::Z, SMALL, 0.0)));
        assert!((0.9..1.1).contains(&(known / slice_ms)), "{known} ms instead of {slice_ms}");
    }
}

/// The volume gets its exact picture, which has very long rays, and then somebody moves the
/// slices beside it.
#[test]
fn pieces_get_smaller_when_something_else_moves() {
    let gpu = Gpu { ray_ms: 20.0, volume_ms: 2000.0, ..GPU };
    let mut pacing = Pacing::default();
    let volume = pass(Look::Volume, UVec2::new(1400, 900), 0.0);
    let (mut alone, mut beside) = (Vec::new(), Vec::new());
    for step in 0..200_u32 {
        let now = f64::from(step) * 50.0;
        let is_moving = step >= 60;
        let slice = pass(Look::Z, SMALL, if is_moving { f64::from(step) / 10.0 } else { 0.0 });
        pacing.want(&[slice.clone(), volume.clone()], now);
        let Some((id, strokes)) = pacing.next(now, |_| true) else { continue };
        let ms = |(stroke, drawn): &(Stroke, Pass)| {
            gpu.time_of(stroke, drawn, if drawn.id == volume.id { &volume } else { &slice })
        };
        let ms = strokes.iter().map(ms).sum();
        pacing.measured(id, ms);
        let is_exact = |quality: &Quality| *quality == Quality::EXACT;
        let has_piece = strokes.iter().any(
            |(stroke, _)| matches!(stroke, Stroke::Piece { quality, .. } if is_exact(quality)),
        );
        if has_piece {
            if is_moving { beside.push(ms) } else { alone.push(ms) }
        }
    }
    let mean = |times: &[f64]| times.iter().sum::<f64>() / num::count(times.len() as u64);
    assert!(alone.len() > 30 && beside.len() > 30, "{alone:.0?} {beside:.0?}");
    assert!(mean(&alone) > 35.0 && mean(&beside) < 28.0, "{alone:.0?} {beside:.0?}");
}

/// The lower half may take much longer than the upper one. Every round has lines of both.
#[test]
fn rounds_take_equally_long_wherever_the_work_is() {
    let volume = pass(Look::Volume, UVec2::new(1400, 900), 0.0);
    let gpu = Gpu { volume_ms: 150.0, ..GPU };
    let time_of = |(stroke, drawn): &(Stroke, Pass)| -> f64 {
        let Stroke::Piece { quality, rects, first, last } = stroke else {
            return gpu.time_of(stroke, drawn, &volume);
        };
        let lines = rects.iter().map(|rect| {
            let (rects, is_low) = (vec![*rect], rect.min.y >= 450);
            let line = Stroke::Piece { quality: *quality, rects, first: *first, last: *last };
            gpu.time_of(&line, drawn, &volume) * if is_low { 1.8 } else { 0.2 }
        });
        lines.sum()
    };
    let mut pacing = Pacing::default();
    pacing.want(std::slice::from_ref(&volume), 0.0);
    let (mut now, mut rounds) = (0.0, Vec::new());
    while !pacing.is_exact(volume.id) {
        let (id, strokes) = pacing.next(now, |_| true).unwrap();
        let ms = strokes.iter().map(time_of).sum();
        rounds.push(ms);
        pacing.measured(id, ms);
        now += if rounds.len() == 1 { REST_MS } else { 16.0 };
    }
    // The first ones find out how quick the GPU is, and the last one has little left to do.
    let [_, _, usual @ .., _] = &rounds[..] else { panic!("{rounds:.0?}") };
    assert!(usual.len() > 8 && usual.iter().all(|ms| (8.0..18.0).contains(ms)), "{rounds:.0?}");
}

/// With wide steps, the next better quality would never seem to fit.
#[test]
fn every_quality_is_little_more_work_than_the_next_one() {
    let size = UVec2::new(1400, 900);
    let slab = pass_through(Look::Z, size, 0.0, 20, &[UVec3::ONE]);
    for pass in [pass(Look::Volume, size, 0.0), slab] {
        let work: Vec<f64> = LADDER[1..].iter().map(|quality| quality.work(&pass)).collect();
        for pair in work.windows(2) {
            let step = pair[0] / pair[1];
            assert!((1.0..1.5).contains(&step), "{step} between {pair:?}");
        }
    }
}

/// The next file is drawn by the same GPU.
#[test]
fn what_is_known_about_the_gpu_outlives_the_viewports() {
    let size = UVec2::new(1400, 900);
    let gpu = Gpu { volume_ms: 24.0, ..GPU };
    let (mut known, _) = gpu.run(size, &[Look::Volume], 1000.0, 1000.0);
    known.want(&[], 1000.0);
    let [first, later] = [Pacing::default(), known].map(|mut pacing| {
        pacing.want(&[pass(Look::Volume, size, 0.0)], 1000.0);
        pacing.next(1000.0, |_| true).unwrap().1.remove(0).0
    });
    assert!(matches!(first, Stroke::Whole(quality) if quality.resolution < 0.5), "{first:?}");
    assert_eq!(later, Stroke::Whole(LADDER[1]));
}

/// Somebody opens a small volume and then makes it as large as the screen.
#[test]
fn exact_pictures_tell_how_long_previews_take() {
    let mut pacing = Pacing::default();
    let mut draw = |step: u32, size: UVec2, ms: f64| {
        let now = f64::from(step) * 16.0;
        pacing.want(&[pass(Look::Volume, size, f64::from(step))], now);
        let (id, mut strokes) = pacing.next(now, |_| true).unwrap();
        pacing.measured(id, ms);
        strokes.remove(0).0
    };
    assert_eq!(draw(0, UVec2::new(60, 48), 0.1), Stroke::Whole(Quality::EXACT));
    // The exact picture would take 27 ms now, and the best preview 3.
    assert_eq!(draw(1, UVec2::new(1400, 900), 1.0), Stroke::Whole(LADDER[1]));
}

#[test]
fn a_slow_moment_is_forgotten() {
    for looks_every in [0.01, 1.0, 4.0] {
        for looks in [&[Look::Z][..], &[Look::X, Look::Y, Look::Z, Look::Volume]] {
            let gpu = Gpu { slice_ms: 0.1, looks_every, busy: 1000.0..1300.0, ..GPU };
            let (_, strokes) = gpu.run(SMALL, looks, 4000.0, 4000.0);
            let worst = |look: Look, times: Range<f64>| {
                resolutions(&strokes, look, times).into_iter().fold(1.0, f64::min)
            };
            let [before, meanwhile, after] = [600.0..1000.0, 1000.0..1500.0, 2500.0..4000.0]
                .map(|times| looks.iter().map(|look| worst(*look, times.clone())).collect());
            let name = format!("every {looks_every} ms, {looks:?}");
            assert_ne!(before, meanwhile, "{name}: not even noticed");
            let (before, after): (Vec<f64>, Vec<f64>) = (before, after);
            for (before, after) in before.iter().zip(&after) {
                assert!(*after >= before * 0.8, "{name}: {before} and then {after}");
            }
            assert_eq!(worst(Look::Z, 2000.0..4000.0), 1.0, "{name}");
        }
    }
}

/// What was too much will probably be too much again. But that may change.
#[test]
fn a_gpu_at_its_limit_is_rarely_asked_for_more() {
    // Milliseconds for a part of the work that the best preview is.
    type Time = fn(f64) -> f64;
    let slow: Time = |part| 40.0 * part;
    let (quick, low_clock): (Time, Time) = (|part| 4.0 * part, |_| 10.0);
    let size = UVec2::new(1400, 900);
    for (then, best) in [(quick, 280), (low_clock, 50)] {
        let mut pacing = Pacing::default();
        let mut draw = |step: u32, time: Time| {
            let (pass, now) = (pass(Look::Volume, size, f64::from(step)), f64::from(step) * 16.0);
            pacing.want(std::slice::from_ref(&pass), now);
            let (id, strokes) = pacing.next(now, |_| true).unwrap();
            let Stroke::Whole(quality) = strokes[0].0 else { panic!("not a preview") };
            let ms = time(quality.work(&pass) / LADDER[1].work(&pass));
            pacing.measured(id, ms);
            (quality, ms)
        };
        let late: Vec<f64> = (0..600).map(|step| draw(step, slow).1).skip(200).collect();
        let too_long = late.iter().filter(|ms| **ms > MOST_MS).count();
        assert!((1..=12).contains(&too_long), "{too_long} of {}", late.len());
        let seen = (600..900).filter(|step| draw(*step, then).0 == LADDER[1]).count();
        assert!(seen > best, "{seen} of 300 instead of {best}");
    }
}

/// Somewhat less resolution is better than pictures that come at uneven times.
#[test]
fn a_quick_screen_shows_every_frame() {
    let refresh_ms = 1000.0 / 120.0;
    let size = UVec2::new(1920, 1080);
    // It would need 10 ms for a picture with 0.57 of the resolution.
    let gpu = Gpu { volume_ms: 320.0, refresh_ms, changes_every: refresh_ms, ..GPU };
    for looks in [&[Look::Volume][..], &[Look::Z, Look::Volume]] {
        let gpu = Gpu { slice_ms: 0.1, ..gpu.clone() };
        let (_, strokes) = gpu.run(size, looks, 4000.0, 4000.0);
        let seen = resolutions(&strokes, Look::Volume, 1000.0..4000.0);
        assert!(seen.len() > 345, "{} of 360 frames, {looks:?}", seen.len());
        let mean = seen.iter().sum::<f64>() / num::count(seen.len() as u64);
        assert!(mean > 0.45 && seen.iter().all(|n| *n > 0.4), "{looks:?}, {mean}: {seen:?}");
    }
    // With one that takes too long for anything, nothing is won.
    let gpu = Gpu { volume_ms: 50.0, least_ms: &[11.0], ..gpu };
    let (_, strokes) = gpu.run(size, &[Look::Volume, Look::Z], 4000.0, 4000.0);
    let seen = |look| resolutions(&strokes, look, 500.0..4000.0);
    assert!(seen(Look::Volume).iter().all(|n| *n > 0.4), "{:?}", seen(Look::Volume));
    assert!(seen(Look::Z).iter().all(|n| *n > 0.99), "{:?}", seen(Look::Z));
    // Nor with one that is quick, and whose reports only come late.
    let gpu = Gpu { volume_ms: 24.0, least_ms: &[0.0], late_ms: 30.0, ..gpu };
    let (_, strokes) = gpu.run(size, &[Look::Volume], 4000.0, 4000.0);
    let seen = resolutions(&strokes, Look::Volume, 500.0..4000.0);
    assert!(seen.len() < 250 && seen.iter().all(|n| *n > 0.99), "{seen:?}");
}

/// All slices of a slab are twice the work of every second one.
#[test]
fn a_quick_gpu_shows_all_slices_of_a_slab_that_moves() {
    let size = UVec2::new(1400, 900);
    let mut pacing = Pacing::default();
    let mut draw = |step: u32| {
        let slab = pass_through(Look::Z, size, f64::from(step), 40, &[UVec3::ONE]);
        pacing.want(&[slab], f64::from(step) * 16.0);
        let (id, mut strokes) = pacing.next(f64::from(step) * 16.0, |_| true).unwrap();
        // Because of its low clock.
        pacing.measured(id, 10.0);
        strokes.remove(0).0
    };
    assert_ne!(draw(0), Stroke::Whole(Quality::EXACT), "nobody knows this GPU");
    assert_eq!((1..100).map(&mut draw).last(), Some(Stroke::Whole(Quality::EXACT)));
}

/// Somebody plays a time series, or moves slowly.
#[test]
fn a_picture_that_changes_rarely_may_take_longer() {
    for (changes_every, times) in
        [(16.0, 9.0..MOST_MS), (32.0, 11.0..16.0), (48.0, 16.0..24.0), (992.0, 16.0..SLOW_MS)]
    {
        let gpu = Gpu { volume_ms: 2000.0, changes_every, ..GPU };
        let end = changes_every * 150.0;
        let (_, strokes) = gpu.run(SMALL, &[Look::Volume], end, end);
        let previews = strokes.iter().filter(|drawn| matches!(drawn.stroke, Stroke::Whole(_)));
        let ms: Vec<f64> = previews.map(|drawn| drawn.ms).skip(50).collect();
        let mean = ms.iter().sum::<f64>() / num::count(ms.len() as u64);
        assert!(times.contains(&mean), "{mean} ms, every {changes_every} ms");
    }
    // The next preview has to wait for pieces of the exact picture. That says nothing about how
    // long previews take.
    let gpu = Gpu { volume_ms: 300.0, changes_every: 200.0, refresh_ms: 1000.0 / 120.0, ..GPU };
    let (_, strokes) = gpu.run(SMALL, &[Look::Volume], 12_000.0, 12_000.0);
    let seen = resolutions(&strokes, Look::Volume, 4000.0..12_000.0);
    assert!(seen.len() > 35 && seen.iter().all(|n| *n > 0.99), "{seen:?}");
}

#[test]
fn nothing_is_drawn_once_the_picture_is_exact() {
    let gpu = Gpu { slice_ms: 30.0, ..GPU };
    let (mut pacing, _) = gpu.run(SMALL, &[Look::Z], 100.0, 1000.0);
    assert!(pacing.is_exact(Look::Z as u32));
    assert_eq!(pacing.wake(3000.0), None);
    assert!(pacing.next(5000.0, |_| true).is_none());
    pacing.want(&[pass(Look::Z, UVec2::new(300, 240), 1.0)], 5000.0);
    assert!(pacing.next(5000.0, |_| true).is_none(), "wanting the same again changes nothing");
}

#[test]
fn a_change_interrupts_the_exact_picture() {
    let (mut pacing, strokes) = GPU.run(SMALL, &[Look::Volume], 100.0, 300.0);
    assert!(!pacing.is_exact(Look::Volume as u32));
    assert!(matches!(strokes.last().unwrap().stroke, Stroke::Piece { last: false, .. }));
    pacing.want(&[pass(Look::Volume, UVec2::new(300, 240), 9.0)], 300.0);
    assert!(matches!(pacing.next(300.0, |_| true).unwrap().1[..], [(Stroke::Whole(_), _)]));
}

/// The pieces that are there show something else.
#[test]
fn a_better_picture_begins_anew_after_a_change() {
    let (mut pacing, _) = GPU.run(SMALL, &[Look::Volume], 100.0, 300.0);
    pacing.want(&[pass(Look::Volume, SMALL, 9.0)], 300.0);
    let (mut firsts, mut pixels) = (0, 0);
    for frame in 0..2000 {
        let now = 300.0 + 16.0 * f64::from(frame);
        let Some((id, round)) = pacing.next(now, |_| true) else { continue };
        pacing.measured(id, 4.0);
        for (stroke, _) in round {
            if let Stroke::Piece { rects, first, .. } = stroke {
                firsts += u32::from(first);
                pixels += rects.iter().map(|rect| rect.size.element_product()).sum::<u32>();
            }
        }
    }
    assert!(pacing.is_exact(Look::Volume as u32));
    assert_eq!((firsts, pixels), (1, SMALL.element_product()), "each pixel is drawn once");
}

#[test]
fn a_busy_gpu_gets_no_more_work() {
    let mut pacing = Pacing::default();
    let mut rounds = Vec::new();
    for i in 1..=5_u32 {
        pacing.want(&[pass(Look::Z, UVec2::new(100, 100), f64::from(i))], 0.0);
        rounds.extend(pacing.next(0.0, |_| true).map(|(id, _)| id));
        assert_eq!(rounds.len(), 2.min(i as usize));
    }
    // The report about the first has been lost.
    pacing.measured(rounds[1], 1.0);
    assert!(pacing.next(0.0, |_| true).is_some());
    pacing.want(&[pass(Look::Z, UVec2::new(100, 100), 9.0)], 0.0);
    assert!(pacing.next(0.0, |_| true).is_some());
}

/// The first round with a program often includes the time to compile it.
#[test]
fn a_single_slow_round_does_not_lower_the_quality() {
    let mut pacing = Pacing::default();
    let mut draw = |step: u32, ms: f64| {
        let (shift, now) = (f64::from(step), f64::from(step) * 16.0);
        pacing.want(&[pass(Look::Volume, UVec2::new(600, 480), shift)], now);
        let (id, strokes) = pacing.next(now, |_| true).unwrap();
        pacing.measured(id, ms);
        let Stroke::Whole(quality) = strokes[0].0 else { panic!("not a preview") };
        quality.resolution
    };
    let first = draw(0, 400.0);
    assert!(first < 1.0, "nobody knows this GPU");
    assert_eq!([draw(1, 0.5), draw(2, 1.0)], [first; 2]);
    // Now it is known to be quick.
    for (step, ms) in (3..).zip([1.0, 1.0, 300.0, 1.0, 1.0]) {
        assert_eq!(draw(step, ms), 1.0, "{step}");
    }
    // Two in a row are no accident.
    draw(8, 40.0);
    assert_eq!(draw(9, 40.0), 1.0);
    let slow = draw(10, 12.0);
    assert!(slow < 1.0);
    // A single quick one says nothing either.
    for step in 11..17 {
        assert_eq!(draw(step, if step % 3 == 0 { 0.1 } else { 13.0 }), slow, "{step}");
    }
}

/// Without a graphics card, a program is compiled when it draws for the first time: the one for
/// previews, and the one for the exact picture. Later, somebody else may need the GPU.
#[test]
fn a_slow_moment_does_not_decide_about_the_rest() {
    let size = UVec2::new(1400, 900);
    for volume_ms in [100.0, 1000.0, 4000.0] {
        for busy in [0.0..0.0, 3000.0..3016.0] {
            let gpu = Gpu { volume_ms, compile_ms: 1000.0, busy, busy_ms: 150.0, ..GPU };
            let (pacing, strokes) = gpu.run(size, &[Look::Volume], 1.0, 4000.0 + 2.0 * volume_ms);
            assert!(pacing.is_exact(Look::Volume as u32), "{volume_ms} ms");
            let parts = parts(&strokes);
            assert!(num::count(parts.len() as u64) < 12.0 + volume_ms / 11.0, "{parts:.0?}");
            let too_long = parts.iter().filter(|ms| **ms > SLOW_MS).count();
            assert!(too_long <= 2, "only what is slow by itself: {parts:.0?}");
        }
    }
}

/// Its program may still be with the compiler.
#[test]
fn what_is_not_ready_is_drawn_later() {
    let id = Look::Volume as u32;
    let size = UVec2::new(1400, 900);
    let mut pacing = Pacing::default();
    let mut now = 0.0;
    let mut want = |pacing: &mut Pacing| {
        pacing.want(&[pass(Look::Volume, size, now / 1000.0)], now);
        for _ in 0..100 {
            assert!(pacing.next(now, |_| false).is_none());
            assert_eq!(pacing.wake(now), Some(now), "it is asked for again");
            assert!(!pacing.is_exact(id));
            now += 16.0;
        }
        now
    };
    let draw = |pacing: &mut Pacing, now: f64| {
        let (round, strokes) = pacing.next(now, |_| true).unwrap();
        pacing.measured(round, 10.0);
        LADDER.iter().position(|quality| strokes[0].0 == Stroke::Whole(*quality)).unwrap()
    };
    let at = want(&mut pacing);
    assert!(pacing.is_blank(id));
    let first = draw(&mut pacing, at);
    // Every fourth picture is a better one, as long as that is not too much.
    let rungs: Vec<usize> = (1..=8)
        .map(|_| {
            let at = want(&mut pacing);
            assert!(!pacing.is_blank(id), "the last picture stays");
            draw(&mut pacing, at)
        })
        .collect();
    let best = *rungs.last().unwrap();
    assert!(best < first && best + 3 >= first, "waiting proves nothing: {first}, {rungs:?}");

    now += REST_MS;
    let mut refused = Vec::new();
    let refuse = |pass: &Pass| {
        refused.push(pass.clone());
        false
    };
    assert!(pacing.next(now, refuse).is_none());
    assert!(!pacing.is_exact(id));
    let (_, strokes) = pacing.next(now, |_| true).unwrap();
    assert!(matches!(strokes[..], [(Stroke::Piece { first: true, .. }, _)]), "{strokes:?}");
    assert_eq!(refused, [strokes[0].1.clone()]);
}

#[test]
fn previews_use_one_ray_and_wider_planes() {
    let mut exact = pass(Look::Volume, UVec2::new(300, 240), 0.0);
    if let PassKind::Volume(volume) = &mut exact.kind {
        volume.rays_per_pixel = 3;
    }
    let drawn = LADDER[1].apply(&exact);
    assert_eq!((volume(&drawn).rays_per_pixel, volume(&drawn).plane_distance), (1, 1.0));
    assert_eq!(drawn.filter, Filter::Fast);
    assert_eq!(volume(&Quality::EXACT.apply(&exact)), volume(&exact));
}

#[test]
fn a_preview_of_a_slab_leaves_out_slices() {
    let size = UVec2::new(300, 240);
    let [thin, thick] = [5, 500].map(|n| pass_through(Look::Z, size, 0.0, n, &[UVec3::ONE]));
    let read = |quality: Quality, pass: &Pass| {
        let drawn = quality.apply(pass);
        let level = plane(&drawn).levels[0];
        (level.first..level.first + level.count).step_by(plane(&drawn).every as usize).collect()
    };
    let slices: Vec<u32> = read(Quality::EXACT, &thin);
    assert_eq!(slices, [254, 255, 256, 257, 258]);
    assert_eq!(read(LADDER[1], &thin), [254, 256, 258]);
    let slices: Vec<u32> = read(LADDER[1], &thick);
    assert_eq!((slices[0], slices[1], slices.len()), (8, 16, 63), "of those from 6 to 505");
}

#[test]
fn an_unknown_gpu_gets_little_work() {
    // Zoomed out over a file without coarser levels, every pixel covers many samples.
    let size = UVec2::new(2000, 1500);
    let mut slab = pass_through(Look::Z, size, 0.0, 500, &[UVec3::ONE]);
    let PassKind::Plane(plane) = &mut slab.kind else { panic!("not a slice") };
    plane.levels[0].grid.step *= 30.0;
    assert!(Quality::EXACT.work(&slab) > 100_000.0);
    for pass in [slab, pass(Look::Volume, size, 0.0)] {
        let mut pacing = Pacing::default();
        pacing.want(std::slice::from_ref(&pass), 0.0);
        let (_, strokes) = pacing.next(0.0, |_| true).unwrap();
        let Stroke::Whole(quality) = strokes[0].0 else { panic!("not a preview") };
        let work = quality.work(&pass);
        assert!(work < 33.0, "{work} million samples");
    }
}

/// `docs/picture.md` says which samples count, and `lens-gpu` reads them.
#[test]
fn every_sample_counts_as_work() {
    let millions = |samples: f64| samples / 1e6;
    let size = UVec2::new(300, 240);
    let pixels = 300.0 * 240.0;
    let mut slice = pass_through(Look::Z, size, 0.0, 10, &[UVec3::ONE]);
    let set = |slice: &mut Pass, filter, step: f64| {
        let PassKind::Plane(plane) = &mut slice.kind else { panic!("not a slice") };
        plane.levels[0].grid.step = DVec2::splat(step);
        plane.base.step = DVec2::splat(0.5);
        plane.base.corner = DVec2::ZERO;
        slice.filter = filter;
    };
    for (filter, step, samples) in [
        (Filter::Linear, 0.5, 4.0),
        (Filter::Linear, 3.0, 16.0),
        (Filter::Nearest, 0.5, 1.0),
        (Filter::Nearest, 3.0, 16.0),
    ] {
        set(&mut slice, filter, step);
        let expected = millions(pixels * (1.0 + samples * 10.0));
        assert!((Quality::EXACT.work(&slice) - expected).abs() < 1e-9, "{filter:?} {step}");
        // At half the resolution, of every second slice, from the samples at the centre only.
        let samples = if filter == Filter::Nearest && step < 1.0 { 1.0 } else { 4.0 };
        let expected = millions(pixels / 4.0 * (1.0 + samples * 5.0));
        let half = Quality { resolution: 0.5, ..LADDER[1] };
        assert!((half.work(&slice) - expected).abs() < 1e-9, "{filter:?} {step}");
    }
    let mut volume = pass(Look::Volume, size, 0.0);
    let rays = f64::from(self::volume(&volume).rays_per_pixel).powi(2);
    let [exact, preview] = [Quality::EXACT, LADDER[1]].map(|quality| quality.work(&volume));
    // Twice as many planes with eight samples each, and those of the GPU's filter count as two.
    assert!((7.9..8.0).contains(&(exact / preview / rays)), "{exact} {preview}");
    volume.channels.push(volume.channels[0]);
    assert!((1.9..2.0).contains(&(Quality::EXACT.work(&volume) / exact)));
}

proptest! {
    /// A reduced picture covers the same part of the data.
    #[test]
    fn less_resolution_shows_the_same_place(
        width in 1_u32..3000, height in 1_u32..3000, rung in 0..LADDER.len(),
    ) {
        let pass = pass(Look::Z, UVec2::new(width, height), 0.0);
        let drawn = LADDER[rung].apply(&pass);
        let (before, after) = (plane(&pass), plane(&drawn));
        for (before, after) in std::iter::once((&before.base, &after.base))
            .chain(before.levels.iter().zip(&after.levels).map(|(a, b)| (&a.grid, &b.grid)))
        {
            let covered = |step: DVec2, size: UVec2| step * size.as_dvec2();
            let error = covered(after.step, drawn.rect.size) - covered(before.step, pass.rect.size);
            prop_assert!(error.abs().max_element() < 1e-6);
            prop_assert_eq!(after.corner, before.corner);
        }
        prop_assert!(drawn.rect.size.cmple(pass.rect.size).all());
    }
}

#[test]
fn a_picture_is_drawn_whatever_its_size() {
    for size in [UVec2::ONE, UVec2::new(1, 400), UVec2::new(700, 3)] {
        for look in [Look::Z, Look::Volume] {
            let mut pacing = Pacing::default();
            pacing.want(&[pass(look, size, 0.0)], 0.0);
            let mut pixels = 0;
            for step in 0..400_u32 {
                let now = f64::from(step) * 100.0;
                let Some((id, strokes)) = pacing.next(now, |_| true) else { continue };
                pacing.measured(id, 5.0);
                if let Stroke::Piece { rects, .. } = &strokes[0].0 {
                    pixels += rects.iter().map(|rect| rect.size.element_product()).sum::<u32>();
                }
            }
            assert!(pacing.is_exact(look as u32), "{size} {look:?}");
            assert!(pixels == size.element_product() || pixels == 0);
        }
    }
}

/// Nothing will change before that one is there.
#[test]
fn a_picture_that_somebody_waits_for_does_not_rest_first() {
    for is_waited_for in [false, true] {
        let mut pacing = Pacing::default();
        pacing.hurry(is_waited_for);
        pacing.want(&[pass(Look::Volume, SMALL, 0.0)], 0.0);
        let (preview, _) = pacing.next(0.0, |_| true).unwrap();
        pacing.measured(preview, 10.0);
        assert!(!pacing.is_exact(Look::Volume as u32));
        assert_eq!(pacing.wake(0.0), Some(if is_waited_for { 0.0 } else { REST_MS }));
        assert_eq!(pacing.next(16.0, |_| true).is_some(), is_waited_for);
    }
}

/// Somebody who chooses another projection sees its rough picture first.
#[test]
fn the_rough_pictures_of_all_projections_come_before_the_exact_ones() {
    let exact = pass(Look::Volume, UVec2::splat(800), 0.0);
    let mut pacing = Pacing::default();
    pacing.want(std::slice::from_ref(&exact), 0.0);
    let (_, strokes) = pacing.next(0.0, |_| true).unwrap();
    let rough = &strokes[0].1;
    assert!(rough.rect.size.cmplt(exact.rect.size).all());
    let mean = |maximum: &Pass| {
        let mut pass = maximum.clone();
        let PassKind::Volume(volume) = &mut pass.kind else { panic!("not a volume") };
        (volume.mode, volume.plane_distance) = (VolumeMode::Mean, 2.0 * volume.plane_distance);
        pass
    };
    let modes = [VolumeMode::Mean, VolumeMode::Maximum];
    let later: Vec<_> = (0..).map_while(|place| pacing.later(&modes, place)).collect();
    assert_eq!(later, [mean(rough), rough.clone(), mean(&exact), exact]);
}
