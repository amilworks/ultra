//! Whether the samples of a file are said to be labels, and what the reader reads to find it out.

use lens_core::glam::UVec3;

use super::{
    contrast::{DEPTH, Level, contrast, document, host, in_sight, look, make_channels, sight},
    *,
};
use crate::{Contrast, Extent};

/// A slice of so many samples across, and its averages down to 256.
fn levels(size: u64, chunk: u64, number: impl Fn(u64, u64) -> u32) -> Vec<Level> {
    let samples = (0..size * size).map(|i| number(i % size, i / size).into()).collect();
    let mut levels = vec![Level { shape: [[1, 1, size, size], [1, 1, chunk, chunk]], samples }];
    while levels.last().is_some_and(|level| level.shape[0][3] > 256) {
        levels.extend(levels.last().map(Level::averaged));
    }
    levels
}

/// Cells of 11 samples across, each with the number that goes with its place. Around them is 0.
fn cells(cells: &[([u64; 2], u32)]) -> impl Fn(u64, u64) -> u32 {
    move |x, y| {
        let is_in = |[cx, cy]: [u64; 2]| x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2) < 31;
        cells.iter().find(|(place, _)| is_in(*place)).map_or(0, |&(_, number)| number)
    }
}

/// Each of these is in another chunk of 512 samples.
const FAR_APART: [([u64; 2], u32); 5] =
    [([90, 100], 7), ([1400, 200], 3), ([700, 900], 21), ([1900, 1700], 12), ([300, 1800], 5)];

/// Cells that touch, with numbers in any order.
fn tissue(x: u64, y: u64) -> u32 {
    let cell = |along: u64, across: u64| {
        let bent = num::count(along) + 6.0 * (num::count(across) / 9.0).sin();
        num::floor_i32((bent + 6.0) / 24.0).unsigned_abs()
    };
    (cell(y, x) * 89 + cell(x, y) * 57) % 251 + 1
}

/// 32 slices of 128 × 128 samples at each time point, four of them in a chunk. In a coarser level
/// each slice is the average of four, and so many of them are in a chunk.
fn volume(times: u64, together: u64, number: impl Fn([u64; 4]) -> u32) -> [Level; 2] {
    const SLICE: usize = 128 * 128;
    let sample = |i: u64| {
        let slice = i / (128 * 128);
        f64::from(number([i % 128, i / 128 % 128, slice % 32, slice / 32]))
    };
    let samples: Vec<f64> = (0..times * 32 * 128 * 128).map(sample).collect();
    let averages = samples.chunks(4 * SLICE).flat_map(|slices| {
        (0..SLICE).map(|i| slices[i..].iter().step_by(SLICE).sum::<f64>() / 4.0)
    });
    let shape = [[times, 8, 128, 128], [1, together, 128, 128]];
    let coarse = Level { shape, samples: averages.collect() };
    [Level { shape: [[times, 32, 128, 128], [1, 4, 128, 128]], samples }, coarse]
}

/// What a glance says, and what a full look.
fn both(levels: &[Level], data_type: &str) -> [Option<bool>; 2] {
    [Extent::Glance, Extent::Full].map(|extent| {
        let found = look(&mut host(levels, data_type, json!({})), extent);
        found.unwrap().looks_like_labels
    })
}

#[test]
fn numbers_of_objects_are_told_beside_their_averages() {
    let numbers = levels(1024, 512, tissue);
    for data_type in ["uint8", "uint16", "int16", "uint32"] {
        assert_eq!(both(&numbers, data_type), [Some(true); 2], "{data_type}");
        assert_eq!(both(&numbers[..1], data_type), [Some(true); 2], "{data_type}, one level");
    }
    // A type that has fractions says that something was measured, and so does a value below zero.
    assert_eq!(both(&numbers, "float32"), [Some(false); 2]);
    let below = |level: Level| {
        let samples = level.samples.iter().map(|sample| sample - 90.0).collect();
        Level { samples, ..level }
    };
    let below: Vec<Level> = numbers.into_iter().map(below).collect();
    assert_eq!(both(&below, "int16"), [Some(false); 2]);
}

/// The average of the numbers of two objects is that of a third one, so averages prove nothing.
#[test]
fn averages_alone_do_not_say_it() {
    let coarse = levels(256, 256, tissue).remove(0);
    let of = |chunk: u64, extent: Extent| {
        let shapes = [[[1, 1, 8192, 8192], [1, 1, chunk, chunk]], coarse.shape];
        let store = coarse.store(1, "uint16").collect();
        let mut host = Host::open(&document(&shapes, "uint16", json!({})), store, LIMITS);
        let found = look(&mut host, extent).unwrap();
        (found.looks_like_labels, host.fetches.len())
    };
    // Nobody reads 128 MiB for this. After a glance, a full look follows that may tell.
    assert_eq!(of(8192, Extent::Full), (Some(false), 1));
    assert_eq!(of(2048, Extent::Glance), (None, 1));
    // Nothing is in the samples of level 0. It takes a few chunks to know that, or a large one.
    assert_eq!(of(512, Extent::Full), (Some(false), 1 + 1 + 1 + 5));
    assert_eq!(of(2048, Extent::Full), (Some(false), 1 + 1));
}

/// One small cell says nothing, and a chunk may hold no other.
#[test]
fn a_few_cells_in_a_large_field_take_some_more_chunks() {
    let levels = levels(2048, 512, cells(&FAR_APART));
    let mut host = host(&levels, "uint16", json!({}));
    let limits = ReaderLimits { fetches: 24, ..LIMITS };
    host.reader = Reader::new(host.reader.dataset, limits);
    let glance = look(&mut host, Extent::Glance).unwrap();
    assert_eq!(host.fetches.len(), 2, "somebody waits for the first picture");
    let Contrast { is_final, middle, outside, looks_like_labels, .. } = glance;
    assert_eq!((is_final, middle, outside, looks_like_labels), (false, None, None, None));

    host.reader.contrast(7, 0, Extent::Full);
    host.work();
    let mut together = Vec::new();
    while !host.waiting.is_empty() {
        together.push(host.waiting.len());
        (0..host.waiting.len()).for_each(|_| host.answer(0));
        host.work();
    }
    // The averages, the cell that is farthest from the ground, another one, and the others.
    assert_eq!(together, [1, 1, 1, 3]);
    let Some((7, Ok(Answer::Contrast(Some(full))))) = host.finished.pop() else { panic!() };
    assert_eq!((full.is_final, full.looks_like_labels), (true, Some(true)));
    assert_eq!((full.window, full.range), (glance.window, glance.range), "they add nothing else");
}

/// There is dust in all 16 chunks, and the reader goes to seven of them at most. It takes both
/// cells to tell.
#[test]
fn it_goes_to_the_chunks_in_which_most_begins_or_ends() {
    let levels = levels(2048, 512, |x, y| {
        let is_in = |cx: u64, cy: u64| x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2) < 2500;
        let is_dust = [x, y].iter().all(|at| (100..102).contains(&(at % 512)));
        match () {
            () if is_in(1200, 200) || is_dust => 9,
            () if is_in(1200, 1200) => 5,
            () => 0,
        }
    });
    assert_eq!(both(&levels, "uint16"), [None, Some(true)]);
}

/// Coarse samples stand for many slices, and a chunk of level 0 has only a few of them.
#[test]
fn in_a_volume_the_next_chunk_is_where_the_objects_are() {
    let two = volume(1, 8, |[x, y, z, _]| {
        let is_in = |cx: u64, cy: u64| x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2) < 150;
        match z {
            8..10 if is_in(30, 40) => 9,
            24..26 if is_in(90, 80) => 5,
            _ => 0,
        }
    });
    assert_eq!(both(&two, "uint8"), [None, Some(true)]);
}

/// Nobody looks at labels again, and the first picture of a volume may be a slice without any.
#[test]
fn a_glance_that_finds_labels_names_a_slice_that_holds_some() {
    let middle = |levels: &[Level], extent: Extent| {
        let found = look(&mut host(levels, "uint16", json!({})), extent).unwrap();
        assert_eq!(found.looks_like_labels, Some(true));
        (found.is_final, found.middle.map(|middle| middle.z))
    };
    // The sample above it stands for three empty slices as well.
    let one = volume(1, 1, |[x, y, z, _]| if z == 24 { tissue(x, y).pow(2) } else { 0 });
    assert_eq!(middle(&one, Extent::Glance), (false, Some(24)));
    // A full look goes closer at another time point than the one that is shown first.
    let series = volume(3, 8, |[x, y, z, time]| match (time, z) {
        (0, 4..8) => tissue(x, y),
        (1 | 2, 24) => tissue(x, y).pow(2),
        _ => 0,
    });
    assert_eq!(middle(&series, Extent::Full), (true, Some(6)));
}

/// It may be on screen long before the server has computed an average.
#[test]
fn a_glance_at_a_slice_can_say_it() {
    let slice = in_sight(0, 0, [[0, 0, 16], [128, 128, 17]]);
    let seen = |chunk: u64| {
        let levels =
            volume(1, 8, |[x, y, z, _]| if z / 4 == chunk { tissue(x, y).pow(2) } else { 0 });
        let mut host = host(&levels, "uint16", json!({}));
        let found = look(&mut host, Extent::GlanceAt(slice))?;
        Some((found.is_final, found.looks_like_labels, found.middle.map(|at| at.z)))
    };
    assert_eq!(seen(4), Some((false, Some(true), Some(16))), "nobody has to look again");
    assert_eq!(seen(1), None, "nothing is in that slice, so somebody has to");

    // Where a few cells do not suffice, it leaves it open.
    let mut host = host(&levels(2048, 512, cells(&FAR_APART)), "uint16", json!({}));
    let all = in_sight(0, 0, [[0; 3], [2048, 2048, 1]]);
    let glance = look(&mut host, Extent::GlanceAt(all)).unwrap();
    assert_eq!((glance.looks_like_labels, host.fetches.len()), (None, 3));
}

/// Nearly every file is a picture. For those it takes no more than the window does.
#[test]
fn a_picture_takes_no_more_chunks() {
    let heights = |x: u64, y: u64| u32::try_from((x * x + y * y) / 5000).unwrap();
    let noise = |x: u64, y: u64| 1000 + u32::try_from(Dice(y * 2048 + x).below(90)).unwrap();
    for (name, levels) in
        [("heights", levels(2048, 512, heights)), ("noise", levels(2048, 512, noise))]
    {
        let mut host = host(&levels, "uint16", json!({}));
        let limits = ReaderLimits { cache_bytes: 1 << 23, ..LIMITS };
        host.reader = Reader::new(host.reader.dataset, limits);
        let glance = look(&mut host, Extent::Glance).unwrap();
        assert_eq!((glance.is_final, glance.looks_like_labels), (true, Some(false)), "{name}");
        assert_eq!(contrast(&mut host), Some(glance), "{name}");
        assert_eq!(host.fetches.len(), 2, "{name}");
    }
}

#[test]
fn only_a_single_channel_can_hold_labels() {
    let Level { samples, .. } = levels(256, 256, tissue).remove(0);
    let shape = [[1, 2, 256, 256], [1, 1, 256, 256]];
    let level = Level { shape, samples: samples.repeat(2) };
    let mut document = document(&[shape], "uint8", json!({}));
    let said = |document: &Document| {
        let mut host = Host::open(document, level.store(0, "uint8").collect(), LIMITS);
        contrast(&mut host).unwrap().looks_like_labels
    };
    assert_eq!(said(&document), Some(true), "two slices");
    make_channels(&mut document, DEPTH);
    assert_eq!(said(&document), Some(false), "two channels");
}

/// Somebody waits for it, and the whole file was looked at before.
#[test]
fn what_is_in_sight_is_not_asked() {
    let levels = levels(2048, 512, cells(&FAR_APART));
    let mut host = host(&levels, "uint16", json!({}));
    let found = look(&mut host, sight(0, 0, [[0; 3], [2048, 2048, 1]])).unwrap();
    assert_eq!((found.looks_like_labels, host.fetches.len()), (None, 2));
}

/// As decimal numbers of 32 bits, these three are the same.
#[test]
fn large_numbers_are_told_apart() {
    let numbers = [1, 2, 3, 1, 2, 3].map(|n| (1 << 26) + n);
    let places = [[40, 40], [90, 200], [200, 100], [150, 30], [140, 170], [220, 220]];
    let three: Vec<_> = places.into_iter().zip(numbers).collect();
    assert_eq!(both(&levels(256, 256, cells(&three)), "uint32"), [Some(true); 2]);
}

/// The server may still unpack the others. A glance does not wait for them.
#[test]
fn the_first_time_points_can_say_it() {
    let mut level = levels(256, 256, tissue).remove(0);
    level.samples = level.samples.repeat(8);
    level.shape[0][0] = 8;
    let facts = json!({"preparing": {"progress": 0.2, "times": 1}});
    let mut host = host(&[level], "uint8", facts);
    let glance = look(&mut host, Extent::Glance).unwrap();
    assert_eq!((glance.is_final, glance.looks_like_labels), (false, Some(true)));
    assert_eq!((glance.middle, glance.outside), (Some(UVec3::new(128, 128, 0)), None));
    assert_eq!(host.fetches.len(), 1);
}

/// It must not take long, however large a chunk is.
#[test]
fn in_a_large_chunk_not_all_slices_are_compared() {
    // These are twice as many samples as are compared. Every second slice is noise.
    let mut dice = Dice(1);
    let mut sample = |i: u64| {
        let [x, y, z] = [i % 512, i / 512 % 512, i >> 18];
        let is_noise = !z.is_multiple_of(2);
        if is_noise { dice.below(251) } else { tissue(x, y).into() }
    };
    let samples = (0..1 << 23).map(|i| u8::try_from(sample(i)).unwrap()).collect();
    let store = BTreeMap::from([("0/c/0/0/0/0".to_owned(), samples)]);
    let document = document(&[[[1, 32, 512, 512]; 2]], "uint8", json!({}));
    let found = contrast(&mut Host::open(&document, store, LIMITS)).unwrap();
    assert_eq!(found.looks_like_labels, Some(true));
}
