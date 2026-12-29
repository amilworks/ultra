//! How a channel is shown whose file does not say it.

use lens_core::{LevelGeometry, glam::UVec3};

use super::*;
use crate::{
    Contrast, Extent, InSight,
    look::{Look, Place, Sample, reach},
};

/// Samples and samples per chunk along t, z, y and x.
pub(super) type Shape = [[u64; 4]; 2];

/// One level of a picture, the last axis fastest. Chunks are never partial.
pub(super) struct Level {
    pub(super) shape: Shape,
    pub(super) samples: Vec<f64>,
}

fn at(n: u64) -> usize {
    usize::try_from(n).unwrap()
}

impl Level {
    /// The next level: averages of 2 × 2 samples.
    pub(super) fn averaged(&self) -> Self {
        let [[t, z, y, x], chunk] = self.shape;
        let size = [t, z, y / 2, x / 2];
        let row = at(x);
        let samples = self.samples.chunks_exact(2 * row).flat_map(|rows| {
            let (upper, lower) = rows.split_at(row);
            let pairs = upper.as_chunks().0.iter().zip(lower.as_chunks().0);
            pairs.map(|([a, b], [c, d])| (a + b + c + d) / 4.0)
        });
        let chunk = [0, 1, 2, 3].map(|axis| chunk[axis].min(size[axis]));
        Self { samples: samples.collect(), shape: [size, chunk] }
    }

    /// Every chunk by its path.
    pub(super) fn store(
        &self,
        level: usize,
        data_type: &str,
    ) -> impl Iterator<Item = (String, Vec<u8>)> {
        let [size, chunk] = self.shape;
        let grid = [0, 1, 2, 3].map(|axis| size[axis] / chunk[axis]);
        positions(&grid).map(move |index| {
            let mut bytes = Vec::new();
            for mut row in positions(&chunk[..3]) {
                row.push(0);
                let first = (0..4)
                    .fold(0, |n, axis| n * size[axis] + index[axis] * chunk[axis] + row[axis]);
                for &sample in &self.samples[at(first)..at(first + chunk[3])] {
                    let whole = num::floor_i32(sample + 0.5);
                    match data_type {
                        "uint8" => bytes.push(u8::try_from(whole).unwrap()),
                        "uint16" => bytes.extend(u16::try_from(whole).unwrap().to_le_bytes()),
                        "uint32" => bytes.extend(u32::try_from(whole).unwrap().to_le_bytes()),
                        "int16" => bytes.extend(i16::try_from(whole).unwrap().to_le_bytes()),
                        _ => bytes.extend(num::narrow(sample).to_le_bytes()),
                    }
                }
            }
            (index.iter().fold(format!("{level}/c"), |path, i| format!("{path}/{i}")), bytes)
        })
    }
}

pub(super) fn document(levels: &[Shape], data_type: &str, ultra: serde_json::Value) -> Document {
    let mut metadata = BTreeMap::new();
    let mut datasets = Vec::new();
    for (i, [size, chunk]) in levels.iter().enumerate() {
        let factor = |axis: usize| num::count(levels[0][0][axis]) / num::count(size[axis]);
        let factors = [1.0, factor(1), factor(3), factor(3)];
        datasets.push(json!({"path": i.to_string(), "coordinateTransformations": [
            {"type": "scale", "scale": factors},
            {"type": "translation", "translation": factors.map(|factor| (factor - 1.0) / 2.0)},
        ]}));
        let array = json!({
            "zarr_format": 3, "node_type": "array", "shape": size, "data_type": data_type,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk}},
            "chunk_key_encoding": {"name": "default"}, "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        });
        metadata.insert(format!("{i}/zarr.json"), array.to_string());
    }
    let axes = json!([
        {"name": "t", "type": "time"}, {"name": "z", "type": "space"},
        {"name": "y", "type": "space"}, {"name": "x", "type": "space"},
    ]);
    let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
        "version": "0.5", "multiscales": [{"axes": axes, "datasets": datasets}],
    }}});
    metadata.insert("zarr.json".to_owned(), group.to_string());
    serde_json::from_value(json!({
        "format": "ultra-lens", "version": 1, "store": "s/", "metadata": metadata, "ultra": ultra,
    }))
    .unwrap()
}

const TIME: &str = r#""name":"t","type":"time""#;
pub(super) const DEPTH: &str = r#""name":"z","type":"space""#;

/// Turns another axis into that of the channels.
pub(super) fn make_channels(document: &mut Document, axis: &str) {
    let group = document.metadata.get_mut("zarr.json").unwrap();
    assert!(group.contains(axis));
    *group = group.replace(axis, r#""name":"c","type":"channel""#);
}

pub(super) fn host(levels: &[Level], data_type: &str, ultra: serde_json::Value) -> Host {
    let shapes: Vec<Shape> = levels.iter().map(|level| level.shape).collect();
    let store = levels.iter().enumerate().flat_map(|(i, level)| level.store(i, data_type));
    Host::open(&document(&shapes, data_type, ultra), store.collect(), LIMITS)
}

pub(super) fn contrast(host: &mut Host) -> Option<Contrast> {
    look(host, Extent::Full)
}

pub(super) fn look(host: &mut Host, extent: Extent) -> Option<Contrast> {
    host.reader.contrast(7, 0, extent);
    host.finish();
    match host.finished.pop() {
        Some((7, Ok(Answer::Contrast(contrast)))) => contrast,
        other => panic!("{other:?}"),
    }
}

const SIZE: usize = 512;

/// A slice that somebody has recorded.
struct Slice {
    samples: Vec<f64>,
    dice: Dice,
}

impl Slice {
    /// Noise around a value.
    fn new(background: f64, sigma: f64) -> Self {
        let mut slice = Self { samples: vec![0.0; SIZE * SIZE], dice: Dice(1) };
        slice.paint(|_, _| true, |noise| background + sigma * noise);
        slice
    }

    /// Changes some samples. Their new value is made from a normal deviate.
    fn paint(&mut self, is_in: impl Fn(usize, usize) -> bool, value: impl Fn(f64) -> f64) {
        for (i, sample) in self.samples.iter_mut().enumerate() {
            if is_in(i % SIZE, i / SIZE) {
                let sum: f64 = (0..4).map(|_| self.dice.within(-0.5, 0.5)).sum();
                *sample = value(sum * 3.0_f64.sqrt());
            }
        }
    }

    /// Cells of six samples across.
    fn cells(mut self, count: usize, value: f64) -> Self {
        for _ in 0..count {
            let [cx, cy] = [(); 2].map(|()| at(self.dice.between(9, SIZE as u64 - 9)));
            let is_in = |x: usize, y: usize| x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2) <= 9;
            self.paint(is_in, |noise| value * (1.0 + 0.1 * noise));
        }
        self
    }

    /// Pixels of the camera that always say the same.
    fn broken(self, count: usize, value: f64) -> Self {
        self.broken_rows(count, 1, value)
    }

    /// So many of them side by side.
    fn broken_rows(mut self, count: usize, length: usize, value: f64) -> Self {
        for _ in 0..count {
            let place = at(self.dice.below((self.samples.len() - length) as u64));
            self.samples[place..place + length].fill(value);
        }
        self
    }

    /// Tissue in the first columns, in which neighbours are alike.
    fn tissue(mut self, columns: usize) -> Self {
        for (i, sample) in self.samples.iter_mut().enumerate() {
            let [x, y] = [i % SIZE, i / SIZE].map(|i| num::count(i as u64));
            if i % SIZE < columns {
                *sample += 1400.0 + 400.0 * (x / 4.0).sin() * (y / 5.0).cos();
            }
        }
        self
    }

    /// A margin that somebody has filled with one number. Its edge is not that of a chunk.
    fn margin(mut self, value: f64) -> Self {
        self.paint(|x, y| x + y / 4 < 150, |_| value);
        self
    }

    /// Something round.
    fn speck(mut self, across: usize, value: f64) -> Self {
        let is_in = |x: usize, y: usize| {
            4 * (x.abs_diff(400).pow(2) + y.abs_diff(300).pow(2)) <= across.pow(2)
        };
        self.paint(is_in, |_| value);
        self
    }

    /// The same out of focus. It gives light to what is around it.
    fn blurred(mut self, across: usize, value: f64) -> Self {
        for (i, sample) in self.samples.iter_mut().enumerate() {
            let far = (i % SIZE).abs_diff(400).pow(2) + (i / SIZE).abs_diff(300).pow(2);
            let far = num::count(far as u64) / num::count(across.pow(2) as u64);
            *sample = (*sample + value * (-4.0 * far).exp()).min(65_535.0);
        }
        self
    }

    /// Lines of single samples in one corner.
    fn threads(mut self, value: f64) -> Self {
        self.paint(|x, y| x < 150 && y < 150 && y % 12 == 5, |noise| value * (1.0 + 0.02 * noise));
        self
    }

    /// The slice and its averages, down to 64 × 64 samples.
    fn levels(self) -> Vec<Level> {
        self.in_chunks(128)
    }

    /// The same in chunks of so many samples across.
    fn in_chunks(self, chunk: u64) -> Vec<Level> {
        let size = SIZE as u64;
        let shape = [[1, 1, size, size], [1, 1, chunk, chunk]];
        let mut levels = vec![Level { shape, samples: self.samples }];
        for _ in 0..3 {
            levels.extend(levels.last().map(Level::averaged));
        }
        levels
    }
}

#[track_caller]
fn assert_window(name: &str, contrast: Option<Contrast>, low: [f64; 2], high: [f64; 2]) {
    let Contrast { window, range, .. } = contrast.expect(name);
    let fits = |value: f64, [from, to]: [f64; 2]| from <= value && value <= to;
    assert!(fits(window.low, low) && fits(window.high, high), "{name}: {window:?}");
    assert!(range.low <= window.low && window.high <= range.high, "{name}: {range:?}");
}

/// Backgrounds are dark but not black, what was recorded is not burnt out, and a few broken
/// pixels do not make everything else black.
#[test]
fn a_window_shows_what_is_there() {
    let noise = || Slice::new(100.0, 10.0);
    let camera = |name: &str, slice: Slice, high: [f64; 2]| {
        let found = contrast(&mut host(&slice.levels(), "uint16", json!({})));
        assert_window(name, found, [55.0, 85.0], high);
    };
    camera("noise", noise(), [115.0, 145.0]);
    camera("a broken pixel", noise().broken(1, 65_535.0), [115.0, 145.0]);
    camera("0.5 % cells", noise().cells(45, 3000.0), [3000.0, 4000.0]);
    camera("one cell in 0.01 % of the slice", noise().cells(1, 3000.0), [2500.0, 4000.0]);
    // These are pale in the averages: the broken pixels are brighter there.
    camera("threads", noise().threads(2000.0), [2000.0, 2200.0]);
    let broken = noise().threads(2000.0).broken(4, 65_535.0);
    camera("threads and broken pixels", broken, [2000.0, 2200.0]);
    // Dust is brighter than everything else. This has 52 samples: too few to count in the
    // overview, but more than a thousandth of a chunk.
    camera("a saturated speck", noise().speck(8, 65_535.0), [115.0, 145.0]);
    let cells = || noise().cells(45, 3000.0);
    camera("cells and a saturated speck", cells().speck(8, 65_535.0), [3000.0, 4000.0]);
    camera("cells and a speck on 12 bits", cells().speck(8, 4095.0), [3000.0, 4100.0]);
    camera("cells and an aggregate", cells().speck(8, 30_000.0), [3000.0, 8000.0]);
    let broken = cells().broken_rows(60, 3, 30_000.0);
    camera("cells and rows of broken pixels", broken, [3000.0, 4500.0]);
    let broken = cells().broken_rows(20, 40, 30_000.0);
    camera("cells and longer rows of broken pixels", broken, [3000.0, 4500.0]);
    let threads = noise().threads(2000.0).speck(8, 30_000.0);
    camera("threads and an aggregate", threads, [2000.0, 4400.0]);
    // These do not stand out from the noise before they are seen at full resolution.
    let faint = noise().threads(280.0).speck(8, 30_000.0);
    camera("faint threads and an aggregate", faint, [280.0, 600.0]);

    // One in 400. Without averages they are as bright as ever.
    let broken = cells().broken(660, 40_000.0).levels();
    let found = contrast(&mut host(&broken[..1], "uint16", json!({})));
    assert_window("cells and many broken pixels", found, [55.0, 85.0], [3000.0, 4500.0]);

    // With 8 bits, nothing is very far from everything else.
    let cells = Slice::new(10.0, 2.0).cells(5, 120.0).speck(26, 255.0).levels();
    let found = contrast(&mut host(&cells, "uint8", json!({})));
    assert_window("8 bits and a saturated place", found, [1.0, 8.0], [120.0, 190.0]);

    // Dark on bright, as in electron microscopy.
    let membranes = Slice::new(180.0, 12.0).threads(30.0).levels();
    let found = contrast(&mut host(&membranes, "uint8", json!({})));
    assert_window("membranes", found, [20.0, 32.0], [205.0, 230.0]);
}

/// The numbers of `docs/picture.md`. There are 24 places, each a chunk with the codes 0 to 63.
/// The first and the last are left out, so it is 61 wide, and the middle of all is 32.
#[test]
fn noise_and_what_is_rare_are_told_by_their_distance() {
    let window = |things: &[u32]| {
        let mut samples: Vec<f64> = (0..24 * 64).map(|i| f64::from(i % 64)).collect();
        for (place, &distance) in samples.as_chunks_mut::<64>().0.iter_mut().zip(things) {
            place[62] = 32.0 + f64::from(distance);
            place[63] = 2.0 * place[62];
        }
        let level = Level { shape: [[1, 24, 8, 8], [1, 1, 8, 8]], samples };
        contrast(&mut host(&[level], "uint16", json!({}))).unwrap().window
    };
    for (things, end) in [
        // Up to 1.5 · 61 it is noise. Then the only thing there is cannot be too far.
        (&[91, 91, 91, 600][..], 600),
        (&[92, 92, 92, 600], 92),
        // One place in 24 may be 4.08 times as far as is usual, two 6.17 times.
        (&[100, 100, 100, 408], 408),
        (&[100, 100, 100, 409], 100),
        (&[100, 100, 100, 616, 616], 616),
        (&[100, 100, 100, 617, 617], 100),
        // The others need not be quite as far, but four fifths of the way.
        (&[100, 100, 100, 100, 401, 500], 500),
        (&[100, 100, 100, 100, 399, 500], 399),
    ] {
        assert_eq!(window(things), Window::new(1.0, 32.0 + f64::from(end)), "{things:?}");
    }
}

/// The window of 24 chunks beside each other, on top of each other or one after the other. Each is
/// a row of eight places with the codes 0 to 63, and the middle of all is 34. All of the first two
/// chunks is as far from it as the area. Then come things at these distances.
fn window_beside_area([times, slices]: [u64; 2], area: u32, things: &[i32]) -> Window {
    let mut samples: Vec<f64> = (0..24 * 8 * 64).map(|i| f64::from(i % 64)).collect();
    let (areas, places) = samples.as_chunks_mut::<64>().0.split_at_mut(16);
    areas.as_flattened_mut().fill(34.0 + f64::from(area));
    for (place, &distance) in places.iter_mut().zip(things).filter(|(_, far)| **far != 0) {
        place[62] = 34.0 + f64::from(distance);
        place[63] = 2.0 * place[62];
    }
    let rows = 24 * 64 / times / slices;
    let level = Level { shape: [[times, slices, rows, 8], [1, 1, 64, 8]], samples };
    contrast(&mut host(&[level], "int16", json!({}))).unwrap().window
}

/// So many things as far as this. None of them touches another.
fn some(count: usize, distance: i32) -> Vec<i32> {
    [distance, 0].repeat(count)
}

/// The numbers of `docs/picture.md` beside an area.
#[test]
fn how_many_things_are_enough_is_told_by_their_distance() {
    let beside = |distance| [distance, 150, distance, 0].repeat(4);
    for (area, things, end) in [
        // Three may be six times as far as the area, and 25 may be anywhere.
        (100, some(3, 600), 600),
        (100, some(3, 601), 100),
        (100, some(24, 10_000), 100),
        (100, some(25, 10_000), 10_000),
        // What is not farther than noise is no area.
        (91, some(3, 10_000), 10_000),
        (92, some(3, 10_000), 92),
        // Things up to twice as far as the area belong to it.
        (100, [some(5, 200), some(2, 500)].concat(), 200),
        (100, [some(5, 201), some(2, 500)].concat(), 500),
        // The others have to be as many as these, if these stand out.
        (100, [some(3, 150), some(3, 600)].concat(), 600),
        (100, [some(4, 150), some(3, 600)].concat(), 150),
        (100, [beside(75), some(3, 600)].concat(), 600),
        (100, [beside(74), some(3, 600)].concat(), 150),
        // Of two that are in the middle, the smaller distance is usual.
        (100, [some(3, 201), some(3, 1000)].concat(), 201),
        // One place in 192 may be 2.76 times as far as the area.
        (100, some(1, 276), 276),
        (100, some(1, 277), 100),
    ] {
        let expected = Window::new(1.0, 34.0 + f64::from(end));
        assert_eq!(window_beside_area([1, 1], area, &things), expected, "{area}, {things:?}");
    }
}

/// What is usual is told by what is dark and by what is bright. It is not nearer than any area.
#[test]
fn both_sides_say_what_is_usual() {
    // On the dark side the area ends 31 from the middle, so that things at 95 are beyond it.
    let window = |things: &[Vec<i32>]| window_beside_area([1, 1], 100, &things.concat());
    assert_eq!(window(&[some(3, 600), some(3, -95)]), Window::new(-61.0, 134.0));
    // 14 places in 192 may be six times as far as the area.
    let bright = (600..614).collect();
    assert_eq!(window(&[bright, some(4, -95)]), Window::new(-61.0, 647.0));
}

/// The same dust may be in all slices and at every time point. What matters is how much of it there
/// is where there is the most.
#[test]
fn dust_that_stays_does_not_become_more() {
    let (one_each, next) = ([1000, 0, 0, 0, 0, 0, 0, 0].repeat(5), vec![0, 0]);
    let [flat, stack, series] = [[1, 1], [1, 24], [24, 1]];
    for (shape, things, end) in [
        // Five may be ten times as far as the area.
        (flat, &one_each, 1000),
        (stack, &one_each, 100),
        (series, &one_each, 100),
        // Three of these are enough, and four others are too many, in whichever slice they are.
        (stack, &[some(3, 600), next.clone(), some(1, 600)].concat(), 600),
        (stack, &[some(1, 600), next.repeat(3), some(3, 600)].concat(), 600),
        (stack, &[some(4, 150), some(3, 600)].concat(), 150),
        (stack, &[some(3, 600), next, some(4, 150)].concat(), 150),
    ] {
        let expected = Window::new(1.0, 34.0 + f64::from(end));
        assert_eq!(window_beside_area(shape, 100, things), expected, "{shape:?}, {things:?}");
    }
    // The same in one row of chunks, each of four places on top of each other.
    for (slices, end) in [([4, 4], 1000), ([4, 12], 100)] {
        let sample = |i: u64| {
            let [z, y, x] = [i / 384, i / 4 % 96, i % 4];
            let (chunk, code) = (y / 4, z % 4 * 16 + y % 4 * 4 + x);
            let is_thing = (4..10).contains(&chunk) && z / 4 * 4 == slices[at(chunk % 2)];
            match code {
                _ if chunk < 2 => 134.0,
                62.. if is_thing => num::count((code - 61) * 1034),
                _ => num::count(code),
            }
        };
        let samples = (0..16 * 96 * 4).map(sample).collect();
        let level = Level { shape: [[1, 16, 96, 4], [1, 16, 4, 4]], samples };
        let found = contrast(&mut host(&[level], "uint16", json!({}))).unwrap().window;
        assert_eq!(found, Window::new(1.0, 34.0 + f64::from(end)), "{slices:?}");
    }
}

/// The numbers of `docs/picture.md` with a second look, which has found something farther away.
#[test]
fn the_overview_says_what_is_usual() {
    // Each place is 8 × 8 samples with the codes 0 to 63, and the middle of all is 32. The same
    // things are in all chunks, and none of them touches another.
    let level = |size: u64, things: &[u32]| {
        let sample = |i: u64| {
            let [x, y] = [i % size % 128, i / size % 128];
            let code = u32::try_from(y % 8 * 8 + x % 8).unwrap();
            let is_one = x / 8 % 3 == 0 && y / 8 % 3 == 0;
            match things.get(at(y / 24 * 6 + x / 24)).filter(|_| is_one && code > 61) {
                Some(distance) => f64::from((32 + distance) * (code - 61)),
                None => f64::from(code),
            }
        };
        let samples = (0..size * size).map(sample).collect();
        Level { shape: [[1, 1, size, size], [1, 1, 128, 128]], samples }
    };
    let window = |averages: &[u32]| {
        let fine = [vec![400; 20], vec![850]].concat();
        let levels = [level(512, &fine), level(256, averages)];
        contrast(&mut host(&levels, "uint16", json!({}))).unwrap().window
    };
    assert_eq!(window(&[200; 4]), Window::new(1.0, 432.0));
    // Averages do not always show that there is something.
    assert_eq!(window(&[]), Window::new(1.0, 882.0));
}

/// How large a thing is does not say whether it matters. A percentile would think so.
#[test]
fn one_bright_thing_does_not_darken_the_others() {
    let window = |slice: Slice, chunk: u64| {
        contrast(&mut host(&slice.in_chunks(chunk), "uint16", json!({})))
    };
    // Dust on tissue, or beside it. It may be in the same chunk as everything else.
    for columns in [150, 300, 420, SIZE] {
        for chunk in [128, 512] {
            let name = format!("dust, {columns} columns of tissue in chunks of {chunk}");
            let tissue = || Slice::new(100.0, 10.0).tissue(columns);
            let low = if columns == SIZE { [500.0, 1200.0] } else { [55.0, 90.0] };
            assert_window(&name, window(tissue(), chunk), low, [1700.0, 2400.0]);
            assert_window(
                &name,
                window(tissue().speck(20, 30_000.0), chunk),
                low,
                [1700.0, 2400.0],
            );
        }
    }
    let cells = || Slice::new(100.0, 10.0).cells(45, 3000.0);
    // Larger than dust, up to a tenth of all samples.
    for (across, value) in [(20, 3e4), (40, 3e4), (100, 3e4), (26, 65_535.0), (180, 65_535.0)] {
        let name = format!("cells and {across} samples of {value}");
        let found = window(cells().speck(across, value), 128);
        assert_window(&name, found, [55.0, 90.0], [2500.0, 4500.0]);
    }
    // The edges are not so bright, and there are more of them.
    for (across, value) in [(20, 1.2e4), (8, 3e4), (20, 3e4), (40, 3e4), (40, 65_535.0)] {
        let name = format!("cells and something blurred, {across} across, {value}");
        let found = window(cells().blurred(across, value), 128);
        assert_window(&name, found, [55.0, 90.0], [2500.0, 4500.0]);
    }
    // At full resolution something uneven looks like many things. The overview has hardly any.
    for chunk in [256, 512] {
        let mut slice = Slice::new(1000.0, 32.0);
        slice.paint(|x, _| x < 200, |noise| 100.0 + 10.0 * noise);
        let is_in = |x: usize, y: usize| x.abs_diff(400).pow(2) + y.abs_diff(300).pow(2) <= 900;
        slice.paint(is_in, |noise| 8000.0 * (1.0 + 0.05 * noise));
        assert_window("something uneven", window(slice, chunk), [55.0, 90.0], [1050.0, 1200.0]);
    }
    // A vessel is in many places, though only one of them is the brightest.
    let mut vessel = Slice::new(100.0, 10.0).cells(45, 700.0);
    vessel.paint(|x, _| (40..44).contains(&x), |noise| 2200.0 + 50.0 * noise);
    assert_window("a vessel", window(vessel, 128), [55.0, 90.0], [2200.0, 2500.0]);
    // There may be some of them, if they are much brighter than everything else is dark.
    let rock = Slice::new(10_000.0, 400.0).cells(150, 5000.0).cells(30, 40_000.0);
    let found = window(rock, 128);
    assert_window("pores and grains of a heavy mineral", found, [3500.0, 4500.0], [10_500.0, 2e4]);
}

/// Glass has less noise than the tissue beside it. That does not make the cells rare.
#[test]
fn glass_beside_tissue_does_not_hide_the_cells() {
    for chunk in [128, 512] {
        for (count, value) in [(20, 1500.0), (45, 3000.0), (45, 20_000.0), (150, 20_000.0)] {
            let high = |columns: usize| {
                let mut slice = Slice::new(500.0, 60.0);
                slice.paint(|x, _| x < columns, |noise| 100.0 + 10.0 * noise);
                let levels = slice.cells(count, value).in_chunks(chunk);
                contrast(&mut host(&levels, "uint16", json!({}))).unwrap().window.high
            };
            let without = high(0);
            for columns in [60, 100, 200, 300, 400] {
                let with = high(columns);
                let name =
                    format!("{count} cells of {value}, {columns} columns, chunks of {chunk}");
                assert!((0.9..1.1).contains(&(with / without)), "{name}: {with}, not {without}");
            }
        }
    }
}

/// A window for what is much brighter than tissue or nuclei darkens them. A few specks of dust are
/// not worth it.
#[test]
fn a_few_bright_things_do_not_darken_all_others() {
    let window = |name: &str, slice: Slice, chunk: u64, high| {
        let found = contrast(&mut host(&slice.in_chunks(chunk), "uint16", json!({})));
        assert_window(&format!("{name}, chunks of {chunk}"), found, [55.0, 90.0], high);
    };
    for (columns, chunk) in [(300, 128), (300, 512), (420, 128), (420, 512)] {
        let tissue = || Slice::new(100.0, 10.0).tissue(columns);
        for count in [1, 3, 8, 20] {
            window("dust on tissue", tissue().cells(count, 30_000.0), chunk, [1700.0, 2400.0]);
        }
        for (count, value) in [(45, 6000.0), (45, 30_000.0), (150, 30_000.0)] {
            window("cells in tissue", tissue().cells(count, value), chunk, [value, 1.3 * value]);
        }
    }
    // All nuclei together fill more than a twentieth of the picture.
    for (nuclei, count) in [(640, 16), (1000, 16), (2000, 3), (2000, 16)] {
        let slice = Slice::new(100.0, 10.0).cells(nuclei, 3000.0).cells(count, 30_000.0);
        window("nuclei and debris", slice, 128, [3000.0, 4500.0]);
    }
}

/// Something may be much farther from what is usual than everything else and fill half of the
/// picture. Then no number of places is enough to say that it is not rare.
#[test]
fn what_many_samples_have_does_not_burn_out() {
    // One part of the background is quieter than the others, so that these hold things, too.
    let cell = |radius: usize, background: f64, value: f64| {
        let mut slice = Slice::new(background, 12.0);
        slice.paint(|x, _| x < 110, |noise| background + 3.0 * noise);
        let round = |x: usize, y: usize| x.abs_diff(300).pow(2) + y.abs_diff(256).pow(2);
        slice.paint(|x, y| round(x, y) < radius * radius, |noise| value + 100.0 * noise);
        slice
    };
    // One level, or several of them.
    for count in [1, 4] {
        let window = |name: &str, slice: Slice, low, high| {
            let found = contrast(&mut host(&slice.levels()[..count], "uint16", json!({})));
            assert_window(&format!("{name}, {count} levels"), found, low, high);
        };
        let (dark, bright) = ([150.0, 180.0], [3000.0, 3400.0]);
        window("a bright cell", cell(180, 200.0, 3000.0), dark, bright);
        window("a dark cell", cell(180, 6e4, 57_000.0), [56_600.0, 57_000.0], [6e4, 60_050.0]);
        // One sample in 15.
        window("a nucleus", cell(75, 200.0, 3000.0), dark, [2800.0, 3400.0]);
        // Samples that are no measurements are none of the many. Here every tile has an edge
        // that was filled.
        let mut tiles = cell(180, 200.0, 3000.0);
        tiles.paint(|x, _| x % 128 < 16, |_| 65_535.0);
        window("a cell in tiles", tiles, dark, bright);
    }
    // Averages of what is no measurement do not count either. One pixel in 250 is broken, and so
    // one average in 16 is too bright.
    let mut dice = Dice(1);
    let pixel = |_| if dice.below(250) == 0 { 65_535.0 } else { dice.within(70.0, 130.0) };
    let window = |samples: Vec<f64>| {
        let mut levels = vec![Level { shape: [[1, 16, 256, 256], [1, 1, 128, 128]], samples }];
        for _ in 0..2 {
            levels.extend(levels.last().map(Level::averaged));
        }
        contrast(&mut host(&levels, "uint16", json!({})))
    };
    let found = window((0..16 * 256 * 256).map(pixel).collect());
    assert_window("broken pixels", found, [70.0, 90.0], [110.0, 130.0]);
    // Nor do they make dust look near.
    let mut dice = Dice(1);
    let pixel = |i: usize| {
        let [x, y] = [i % 128, i / 256 % 128];
        let noise: f64 = (0..4).map(|_| dice.within(-9.0, 9.0)).sum();
        match [x % 32, y % 32] {
            _ if dice.below(250) == 0 => 65_535.0,
            _ if (100..106).contains(&x) && (100..106).contains(&y) => 8000.0,
            [0..6, 0..6] => 1000.0 + noise,
            _ => 100.0 + noise,
        }
    };
    let found = window((0..16 * 256 * 256).map(pixel).collect());
    assert_window("broken pixels, cells and dust", found, [60.0, 90.0], [1000.0, 1100.0]);
}

/// The background of a mask, or one that was set to 0, may be as far from everything else as a
/// margin. But then what is a little brighter must not be as dark.
#[test]
fn nothing_vanishes_in_an_empty_background() {
    // Numbered cells. Only two are so large that no background is beside their middle. It is far
    // from their numbers, but not from those of the others. In a part of a larger mask it is far
    // from all of them.
    for first in [1, 100] {
        let mut cells = Slice::new(0.0, 0.0);
        for number in 0..18 {
            let (left, top) = (number % 6 * 80 + 20, number / 6 * 160 + 40);
            let size = if [8, 9].contains(&number) { 86 } else { 24 };
            let is_in = |x: usize, y: usize| {
                (left..left + size).contains(&x) && (top..top + size).contains(&y)
            };
            cells.paint(is_in, |_| num::count(first + number as u64));
        }
        let mut levels = cells.levels();
        // Both looks see all of it.
        levels.iter_mut().for_each(|level| level.shape[1] = level.shape[0]);
        let found = contrast(&mut host(&levels, "uint8", json!({})));
        let last = num::count(first + 17);
        assert_window(&format!("a mask from {first}"), found, [0.0, 0.0], [last - 1.0, last]);
    }
    // The closer look sees only the bright cell, from which 0 is far.
    let mut cells = Slice::new(0.0, 0.0);
    for (at, value) in [([110, 110], 400.0), ([448, 320], 4000.0)] {
        let round = |x: usize, y: usize| x.abs_diff(at[0]).pow(2) + y.abs_diff(at[1]).pow(2);
        cells.paint(|x, y| round(x, y) < 60 * 60, |noise| value * (1.0 + 0.05 * noise));
    }
    let found = contrast(&mut host(&cells.levels(), "uint16", json!({})));
    assert_window("cells that were cut out", found, [0.0, 0.0], [4000.0, 5000.0]);
}

/// Such a number is no measurement, even if many samples have it.
#[test]
fn a_margin_does_not_stretch_the_window() {
    for value in [0.0, 65_535.0] {
        // Signed numbers are often stored like this.
        let mut slice = Slice::new(100.0, 10.0).cells(45, 3000.0);
        slice.samples.iter_mut().for_each(|sample| *sample += 32_768.0);
        let found = contrast(&mut host(&slice.margin(value).levels(), "uint16", json!({})));
        assert_window("offset", found, [32_820.0, 32_850.0], [35_700.0, 36_800.0]);
        let Window { low, high } = found.unwrap().range;
        assert!(low <= value && value <= high, "the range holds everything");
    }
    let land = Slice::new(500.0, 40.0).margin(-9999.0).levels();
    let found = contrast(&mut host(&land, "int16", json!({})));
    assert_window("elevation", found, [320.0, 420.0], [580.0, 680.0]);
    // Half of the tiles are missing.
    let mut half = Slice::new(100.0, 10.0).cells(45, 3000.0);
    half.paint(|x, _| x < SIZE / 2, |_| 65_535.0);
    let found = contrast(&mut host(&half.levels(), "uint16", json!({})));
    assert_window("half of it", found, [55.0, 85.0], [3000.0, 4000.0]);
    // Little else is there, but enough to know what is usual.
    let mut narrow = Slice::new(32_868.0, 10.0);
    narrow.paint(|x, _| x >= 60, |_| 0.0);
    let found = contrast(&mut host(&narrow.levels(), "uint16", json!({})));
    assert_window("a narrow piece", found, [32_820.0, 32_860.0], [32_880.0, 32_920.0]);
    // Close to the others, it may be the ground.
    let cells = Slice::new(100.0, 10.0).cells(45, 3000.0).margin(0.0).levels();
    let found = contrast(&mut host(&cells, "uint16", json!({})));
    assert_window("no offset", found, [0.0, 0.0], [3000.0, 4000.0]);
    // More than half of the samples are the same, and most of the others are the margin. So it is
    // also what is in the middle, but still the dark end, and in the negative the bright one.
    let mut quiet = Slice::new(40.0, 0.3);
    for i in 0..9 {
        let (cx, cy) = (146 + i % 3 * 128, 60 + i / 3 * 128);
        let is_cell = |x: usize, y: usize| x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2) <= 16;
        quiet.paint(is_cell, |noise| if i == 0 { 230.0 } else { 200.0 } + 8.0 * noise);
    }
    let quiet = quiet.margin(0.0);
    let samples = quiet.samples.iter().map(|sample| 255.0 - sample).collect();
    let negative = Slice { samples, dice: Dice(1) };
    for (name, slice, low, high) in [
        ("a quiet background", quiet, [0.0, 0.0], [220.0, 255.0]),
        ("its negative", negative, [0.0, 35.0], [255.0, 255.0]),
    ] {
        let found = contrast(&mut host(&slice.levels(), "uint8", json!({})));
        assert_window(name, found, low, high);
    }
    // Not many samples have the largest code because they were too bright to be measured, but
    // because there are few codes.
    let mut lamp = Slice::new(20.0, 1.0);
    lamp.paint(|x, _| x < 100, |noise| 200.0 + noise);
    let found = contrast(&mut host(&lamp.levels(), "uint8", json!({})));
    assert_window("a lamp", found, [15.0, 19.0], [201.0, 205.0]);
}

/// The closer look is at one end of the window. What could not be measured there says nothing about
/// the other end.
#[test]
fn a_speck_at_one_end_does_not_move_the_other() {
    let window = |slice: Slice, data_type: &str| {
        contrast(&mut host(&slice.levels(), data_type, json!({}))).unwrap().window
    };
    // Glass in one chunk. It is farther from the tissue than the nuclei are.
    let with = |nuclei: usize| {
        let mut slice = Slice::new(3000.0, 60.0).cells(nuclei, 4500.0);
        slice.paint(|x, y| x >= 384 && (256..384).contains(&y), |noise| 100.0 + 10.0 * noise);
        slice
    };
    let tissue = || with(300);
    let high = window(tissue(), "uint16").high;
    assert!((4500.0..5500.0).contains(&high), "{high}");
    for across in [6, 12, 20, 40] {
        let found = window(tissue().speck(across, 65_535.0), "uint16");
        assert_eq!(found.high, high, "a speck, {across} across");
    }
    for wide in [1, 2, 4] {
        let mut slice = tissue();
        slice.paint(|x, _| x >= SIZE - wide, |_| 65_535.0);
        assert_eq!(window(slice, "uint16").high, high, "an edge, {wide} wide");
    }
    // The other way round: a hole at the summit, far above the ground.
    let land = || Slice::new(200.0, 1.0).blurred(400, 2800.0);
    let low = window(land(), "float32").low;
    assert!((190.0..220.0).contains(&low), "{low}");
    for across in [6, 10, 14] {
        let found = window(land().speck(across, -9999.0), "float32");
        assert_eq!(found.low, low, "a hole, {across} across");
    }
    // These are everywhere, but both looks have found them. So what many samples have still counts.
    let mut slice = with(800);
    slice.paint(|x, y| x % 64 < 36 && x % 16 < 4 && y % 128 < 4, |_| 65_535.0);
    let found = window(slice, "uint16");
    assert!((4000.0..5500.0).contains(&found.high), "many specks: {found:?}");
    // Broken pixels are everywhere, and so are averages of them.
    let broken = Slice::new(1000.0, 30.0).broken(600, 0.0).broken(600, 65_535.0);
    let found = window(broken, "uint16");
    assert!(found.low > 900.0 && found.high < 1100.0, "broken pixels: {found:?}");
}

/// The closer look goes to dust on glass if it is the brightest of all. Then everything else is
/// still there.
#[test]
fn a_saturated_speck_hides_nothing_else() {
    let slide = || {
        let mut slice = Slice::new(10_000.0, 300.0).cells(100, 40_000.0);
        slice.paint(|x, _| x >= 200, |noise| 100.0 + 10.0 * noise);
        slice
    };
    let window = |name: &str, slice: Slice| {
        let found = contrast(&mut host(&slice.levels(), "uint16", json!({})));
        assert_window(name, found, [55.0, 90.0], [40_000.0, 48_000.0]);
    };
    for across in [0, 6, 10, 12, 20, 40] {
        window(&format!("a speck, {across} across"), slide().speck(across, 65_535.0));
    }
    // What is nearly as bright may be made from such samples, too.
    let mut two = slide().speck(12, 65_535.0);
    two.paint(|x, y| (300..310).contains(&x) && (100..110).contains(&y), |_| 60_000.0);
    window("another one", two);
    let mut five = slide();
    five.paint(|x, y| x >= 400 && x % 24 < 8 && (300..308).contains(&y), |_| 65_535.0);
    window("five specks", five);
    // A column that is too bright has pale averages. Those of dust are brighter, so the closer
    // look goes there. Nothing says that the dust was measured well.
    for dust in [30_000.0, 36_000.0, 40_000.0] {
        let mut slice = Slice::new(100.0, 10.0).cells(6, 3000.0);
        slice.paint(|x, y| (400..408).contains(&x) && (300..308).contains(&y), |_| dust);
        slice.paint(|x, _| x == 301, |_| 65_535.0);
        let found = contrast(&mut host(&slice.in_chunks(512), "uint16", json!({})));
        assert_window(&format!("dust of {dust}"), found, [55.0, 90.0], [3000.0, 4500.0]);
    }
    // Around a speck that is out of focus its light was measured. That is no other thing.
    let blurred = |slice: Slice, across| {
        contrast(&mut host(&slice.blurred(across, 2e6).levels(), "uint16", json!({})))
    };
    let found = blurred(Slice::new(100.0, 10.0), 30);
    assert_window("a blurred speck", found, [55.0, 90.0], [150.0, 500.0]);
    let found = blurred(Slice::new(100.0, 10.0).tissue(300), 40);
    assert_window("a blurred speck beside tissue", found, [55.0, 90.0], [1700.0, 2400.0]);
}

/// The edge of a picture may be too bright. The cells are still what they are, also those that the
/// closer look goes to because the edge is in the same chunk.
#[test]
fn a_saturated_edge_does_not_burn_the_cells() {
    let high = |slice: Slice, chunk: u64| {
        contrast(&mut host(&slice.in_chunks(chunk), "uint16", json!({}))).unwrap().window.high
    };
    for (tissue, count, value, paler, chunk) in [
        (300, 45, 15_000.0, 8000.0, 512),
        (420, 20, 8000.0, 4800.0, 256),
        (420, 20, 8000.0, 4800.0, 128),
        (420, 12, 8000.0, 4800.0, 256),
    ] {
        let cells = || Slice::new(100.0, 10.0).tissue(tissue).cells(count, value).cells(1, paler);
        let expected = high(cells(), chunk);
        for wide in [2, 4, 8] {
            let mut slice = cells();
            slice.paint(|x, _| x < wide, |_| 65_535.0);
            let found = high(slice, chunk);
            let name = format!("{count} cells of {value}, chunks of {chunk}, an edge of {wide}");
            assert!((found / expected - 1.0).abs() < 0.1, "{name}: {found}, not {expected}");
        }
    }
    // Where every second sample of a column is too bright, its averages are paler than the cells.
    // So the window did not end there, and the cells are nothing of that kind.
    for chunk in [128, 256] {
        let cells = || Slice::new(100.0, 10.0).tissue(300).cells(45, 17_000.0);
        let mut slice = cells();
        slice.paint(|x, y| x == SIZE - 1 && y % 2 == 0, |_| 65_535.0);
        assert_eq!(high(slice, chunk), high(cells(), chunk), "chunks of {chunk}");
    }
}

/// A vessel may be too bright from one side of a picture to the other. If most cells lie beside it,
/// few of them are left in the overview. That does not make them rare.
#[test]
fn a_saturated_vessel_does_not_burn_the_cells_beside_it() {
    let vessel = |x: usize| 256 + x / 8;
    let cells = |beside: usize| {
        let mut slice = Slice::new(330.0, 18.0);
        slice.paint(|x, _| x < 100, |noise| 100.0 + 10.0 * noise);
        let beside = (0..beside).map(|i| {
            let x = 112 + i * 390 / beside;
            (x, if i % 2 == 0 { vessel(x) - 18 } else { vessel(x) + 18 })
        });
        for (cx, cy) in beside.chain([(180, 90)]) {
            let is_in = |x: usize, y: usize| x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2) <= 25;
            slice.paint(is_in, |noise| 2600.0 * (1.0 + 0.1 * noise));
        }
        slice
    };
    let high = |slice: Slice, chunk| {
        contrast(&mut host(&slice.in_chunks(chunk), "uint16", json!({}))).unwrap().window.high
    };
    for (beside, wide, chunk) in
        [(10, 4, 512), (10, 8, 512), (20, 8, 512), (20, 8, 256), (20, 8, 128)]
    {
        let expected = high(cells(beside), chunk);
        let mut slice = cells(beside);
        slice.paint(|x, y| (2 * y).abs_diff(2 * vessel(x)) < wide, |_| 65_535.0);
        let found = high(slice, chunk);
        let name = format!("{beside} cells beside {wide} samples, chunks of {chunk}");
        assert!((found / expected - 1.0).abs() < 0.1, "{name}: {found}, not {expected}");
    }
}

/// The closer look sees small things in the tissue that averages hide. They do not make the cells
/// rare.
#[test]
fn small_holes_in_tissue_do_not_burn_the_cells() {
    let vessel = |x: usize| 256 + x / 8;
    let cells = |holes: usize| {
        let mut slice = Slice::new(330.0, 18.0);
        let mut dice = Dice(5);
        for _ in 0..holes {
            let [cx, cy] = [(); 2].map(|()| at(dice.between(9, SIZE as u64 - 9)));
            let is_in = |x: usize, y: usize| x.abs_diff(cx) + y.abs_diff(cy) <= 1;
            slice.paint(is_in, |noise| 180.0 + 13.0 * noise);
        }
        slice.paint(|x, _| x < 100, |noise| 100.0 + 10.0 * noise);
        let beside = (0..4).map(|i| (112 + 97 * i, vessel(112 + 97 * i) + 36 * (i % 2) - 18));
        let others = (0..6).map(|i| (150 + 56 * i, if i % 2 == 0 { 90 } else { 440 }));
        for (cx, cy) in beside.chain(others) {
            let is_in = |x: usize, y: usize| x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2) <= 25;
            slice.paint(is_in, |noise| 2600.0 * (1.0 + 0.1 * noise));
        }
        slice
    };
    let high = |slice: Slice| {
        contrast(&mut host(&slice.in_chunks(512), "uint16", json!({}))).unwrap().window.high
    };
    for holes in [20, 60] {
        let expected = high(cells(holes));
        let mut slice = cells(holes);
        slice.paint(|x, y| (2 * y).abs_diff(2 * vessel(x)) < 4, |_| 65_535.0);
        let found = high(slice);
        assert!((found / expected - 1.0).abs() < 0.1, "{holes} holes: {found}, not {expected}");
    }
}

/// Holes without a measurement are everywhere on the dark side. That says nothing about a tower.
#[test]
fn holes_do_not_make_a_tower_usual() {
    let window = |holes: usize| {
        let mut slice = Slice::new(600.0, 1.0);
        for (i, sample) in slice.samples.iter_mut().enumerate() {
            let [x, y] = [i % SIZE, i / SIZE].map(|i| num::count(i as u64));
            *sample += 60.0 * (x / 60.0).sin() * (y / 50.0).cos();
        }
        slice.paint(|x, y| x.abs_diff(100) < 5 && y.abs_diff(200) < 5, |_| 1600.0);
        contrast(&mut host(&slice.broken(holes, -9999.0).in_chunks(512), "int16", json!({})))
    };
    for holes in [0, 300, 600] {
        assert_window(&format!("{holes} holes"), window(holes), [530.0, 545.0], [655.0, 670.0]);
    }
}

/// Where most of a chunk has no value, one place is a large share of the others. In a small cell it
/// touches all of them.
#[test]
fn one_saturated_sample_is_not_everywhere() {
    // How bright two colours are to each other, known in the cells only.
    let window = |radius: usize, clipped: usize| {
        let mut slice = Slice::new(f64::NAN, 0.0);
        let ratios = [0.5, 1.5, 1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 1.45, 1.35, 1.25, 1.15];
        for (i, ratio) in ratios.into_iter().enumerate() {
            let (cx, cy) = (64 + i % 4 * 128, 64 + i / 4 * 128);
            let far = |x: usize, y: usize| x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2);
            let is_in = |x: usize, y: usize| far(x, y) <= radius.pow(2);
            slice.paint(is_in, |noise| ratio * (1.0 + 0.03 * noise));
        }
        slice.samples[60 * SIZE + 64..][..clipped].fill(100.0);
        contrast(&mut host(&slice.levels(), "float32", json!({}))).unwrap().window
    };
    for radius in [7, 14] {
        let (expected, found) = (window(radius, 0), window(radius, 1));
        assert!((found.high - expected.high).abs() < 0.05, "{radius}: {found:?}, not {expected:?}");
    }
}

#[test]
fn a_window_is_in_physical_units() {
    // Computed tomography: air, a body, some bone and a clip.
    let mut slice = Slice::new(24.0, 15.0);
    let round = |x: usize, y: usize| x.abs_diff(256).pow(2) + y.abs_diff(256).pow(2);
    slice.paint(|x, y| round(x, y) < 180 * 180, |noise| 1064.0 + 20.0 * noise);
    slice.paint(|x, y| round(x, y) < 40 * 40, |noise| 1900.0 + 100.0 * noise);
    let levels = slice.broken(3, 32_000.0).levels();
    let scaled = |slope: i32, intercept: i32| {
        let ultra = json!({"channels": [{"slope": slope, "intercept": intercept, "unit": "HU"}]});
        contrast(&mut host(&levels, "int16", ultra))
    };
    assert_window("CT", scaled(1, -1024), [-1030.0, -1000.0], [1000.0, 1250.0]);
    // Here the largest code is the smallest value.
    let (plain, inverted) = (scaled(1, 0).unwrap(), scaled(-2, 1000).unwrap());
    let inside_out = |w: Window| Window::new(1000.0 - 2.0 * w.high, 1000.0 - 2.0 * w.low);
    let [window, range] = [plain.window, plain.range].map(inside_out);
    assert_eq!((inverted.window, inverted.range), (window, range));
    assert_eq!(inverted.outside, plain.outside.map(|value| 1000.0 - 2.0 * value));
}

#[test]
fn only_samples_with_a_value_count() {
    let mut slice = Slice::new(0.5, 0.1);
    slice.paint(|x, _| x < 200, |_| f64::NAN);
    slice.paint(|x, _| x >= 400, |_| -9999.0);
    let levels = slice.broken(30, 1e20).broken(30, -1e30).levels();
    let found = contrast(&mut host(&levels[..1], "float32", json!({"no_data": -9999})));
    assert_window("floats", found, [0.15, 0.3], [0.7, 0.85]);
    assert!(found.unwrap().range.high > 9e19, "the range holds everything");
    // One pixel in 250 is broken where there are values.
    let mut dice = Dice(1);
    let pixel = |i: usize| match i % 128 {
        0..24 if dice.below(250) == 0 => 65_535.0,
        0..24 => dice.within(70.0, 130.0),
        _ => f64::NAN,
    };
    let shape = [[1, 16, 256, 256], [1, 1, 128, 128]];
    let mut levels = vec![Level { shape, samples: (0..16 * 256 * 256).map(pixel).collect() }];
    for _ in 0..2 {
        levels.extend(levels.last().map(Level::averaged));
    }
    let found = contrast(&mut host(&levels, "float32", json!({})));
    assert_window("broken pixels", found, [70.0, 90.0], [110.0, 130.0]);
}

/// Zeros around a brain that was cut out are no measurements. Among them, its vessels would
/// be too few to count.
#[test]
fn a_mask_does_not_decide_what_is_rare() {
    let mut slice = Slice::new(0.0, 0.0);
    slice.paint(|x, y| x < 200 && y < 200, |noise| 500.0 + 40.0 * noise);
    slice.paint(|x, y| x == 100 && y < 200, |noise| 2000.0 + 50.0 * noise);
    let found = contrast(&mut host(&slice.levels()[..1], "uint16", json!({})));
    assert_window("brain", found, [0.0, 0.0], [2000.0, 2200.0]);
}

#[test]
fn without_a_difference_there_is_no_window() {
    let flat = Slice::new(500.0, 0.0).levels();
    assert_eq!(contrast(&mut host(&flat, "uint16", json!({}))), None);
    assert_eq!(contrast(&mut host(&flat, "uint16", json!({"no_data": 500}))), None);
    // The averages of a chessboard are all the same. The board is not.
    let mut board = Slice::new(50.0, 0.0);
    board.paint(|x, y| (x + y) % 2 == 0, |_| 150.0);
    let shows = |levels: &[Level], data_type: &str, low: f64, high: f64| {
        let window = Window::new(low, high);
        let found = contrast(&mut host(levels, data_type, json!({}))).unwrap();
        assert_eq!((found.window, found.range, found.is_final), (window, window, true));
    };
    shows(&board.levels(), "uint16", 50.0, 150.0);
    // Two samples are too few to leave some of them out.
    let two = Level { shape: [[1, 1, 1, 2]; 2], samples: vec![3.0, 7.0] };
    shows(&[two], "uint16", 3.0, 7.0);
    // The brightest samples do not count if a camera could not measure them. In a mask there
    // is nothing else.
    let mut mask = Slice::new(0.0, 0.0);
    mask.paint(|x, y| (x + y) % 2 == 0, |_| 255.0);
    shows(&mask.levels(), "uint8", 0.0, 255.0);
}

#[test]
fn the_first_the_middle_and_the_last_time_point_stand_for_all() {
    let brightness = [10.0, 60_000.0, 500.0, 60_000.0, 60_000.0, 1000.0];
    // A quarter of what may be looked at shows one of them as a whole.
    let samples = (0..6 * 8 * 256_u32).map(|i| brightness[i as usize / 2048] + f64::from(i % 4));
    let samples: Vec<f64> = samples.collect();
    let paths =
        |host: &Host| host.fetches.iter().map(|fetch| fetch.path.clone()).collect::<Vec<_>>();
    // Alone in their chunks, or in twos, or all in one chunk. If all chunks are needed anyway,
    // nothing is gained by leaving some of the time points out.
    for (times, expected, high) in
        [(1, vec![0, 2, 5], 1003.0), (2, vec![0, 1, 2], 60_003.0), (6, vec![0], 60_003.0)]
    {
        let window = Window::new(10.0, high);
        let shape = [[6, 8, 16, 16], [times, 1, 16, 16]];
        let mut host = host(&[Level { shape, samples: samples.clone() }], "uint16", json!({}));
        let found = contrast(&mut host).unwrap();
        assert_eq!((found.window, found.range, found.is_final), (window, window, true));
        let all = |t| (0..8).map(move |z| format!("0/c/{t}/{z}/0/0"));
        assert_eq!(paths(&host), expected.into_iter().flat_map(all).collect::<Vec<_>>());
    }
    // Three such chunks would be too much.
    let large = document(&[[[9, 1, 5000, 6000], [1, 1, 5000, 6000]]], "uint8", json!({}));
    let mut host = Host::open(&large, BTreeMap::new(), LIMITS);
    assert_eq!(contrast(&mut host), None);
    assert_eq!(paths(&host), ["0/c/0/0/0/0", "0/c/8/0/0/0"]);
}

/// A decoder has to go to each time point of a video, through all pictures since the last key.
#[test]
fn a_video_is_looked_at_in_few_places() {
    let looked_at = |facts: serde_json::Value| {
        let shape = [[40, 3, 64, 64], [1, 3, 64, 64]];
        let mut host = Host::open(&document(&[shape], "uint8", facts), BTreeMap::new(), LIMITS);
        host.reader.measure(1, 0, 16, None);
        host.finish();
        host.fetches.iter().map(|fetch| fetch.path.clone()).collect::<Vec<_>>()
    };
    assert_eq!(looked_at(json!({"video": {}})), ["0/c/0/0/0/0", "0/c/19/0/0/0", "0/c/39/0/0/0"]);
    assert_eq!(looked_at(json!({})).len(), 24);
}

/// Cells flash, and a series may begin with its brightest pictures.
#[test]
fn what_is_bright_for_a_moment_does_not_burn_out() {
    for (name, bright) in [("a flash", 10..14), ("the first pictures", 0..2)] {
        let mut samples = Vec::new();
        for time in 0..48 {
            let mut slice = Slice::new(100.0, 10.0).cells(45, 500.0);
            if bright.contains(&time) {
                slice.paint(|x, y| (x / 24 + y / 24) % 8 == 0, |noise| 5000.0 + 100.0 * noise);
            }
            samples.extend(slice.samples);
        }
        let shape = [[48, 1, 512, 512], [1, 1, 512, 512]];
        let found = contrast(&mut host(&[Level { shape, samples }], "uint16", json!({})));
        assert_window(name, found, [55.0, 90.0], [5000.0, 5500.0]);
    }
}

/// Some pyramids go down to a single sample. That says nothing about the data.
#[test]
fn a_level_that_is_too_small_is_no_overview() {
    let mut levels = Slice::new(100.0, 10.0).cells(3, 3000.0).levels();
    for _ in 0..6 {
        levels.extend(levels.last().map(Level::averaged));
    }
    assert_eq!(levels.last().map(|level| level.samples.len()), Some(1));
    let found = contrast(&mut host(&levels, "uint16", json!({})));
    assert_window("three cells", found, [55.0, 85.0], [2500.0, 4000.0]);
}

/// It has few places. If they were tiny, each would hold hardly more than is left out.
#[test]
fn a_small_picture_shows_what_is_there_too() {
    for size in [40, 64, 100] {
        let mut slice = Slice::new(100.0, 10.0);
        let is_cell = |x: usize, y: usize| x.abs_diff(400).pow(2) + y.abs_diff(300).pow(2) < 20;
        slice.paint(is_cell, |noise| 3000.0 + 100.0 * noise);
        let row = |y: usize| &slice.samples[y * SIZE + 400 - size / 2..][..size];
        let samples = (300 - size / 2..).take(size).flat_map(row).copied().collect();
        let level = Level { shape: [[1, 1, size as u64, size as u64]; 2], samples };
        let found = contrast(&mut host(&[level], "uint16", json!({})));
        assert_window(&format!("{size} × {size}"), found, [55.0, 90.0], [2900.0, 3300.0]);
    }
}

/// Nobody waits for gigabytes to see a first picture.
#[test]
fn the_work_is_bounded() {
    // Fetches from the coarsest level and from level 0. All chunks are empty.
    let fetches = |levels: &[Shape]| {
        let mut host = Host::open(&document(levels, "uint8", json!({})), BTreeMap::new(), LIMITS);
        assert_eq!(contrast(&mut host), None);
        let coarsest = format!("{}/", levels.len() - 1);
        let coarse = host.fetches.iter().filter(|fetch| fetch.path.starts_with(&coarsest)).count();
        (coarse, host.fetches.len() - coarse)
    };
    let single = |size, chunk| fetches(&[[size, chunk]]).0;
    assert_eq!(single([1, 400, 64, 64], [1, 1, 64, 64]), 24, "many small chunks");
    assert_eq!(single([1, 40, 1024, 1024], [1, 1, 1024, 1024]), 16, "16 MiB");
    assert_eq!(single([9, 40, 2048, 2048], [1, 1, 2048, 2048]), 9, "three of each time point");
    assert_eq!(single([1, 400, 400, 400], [1, 200, 200, 200]), 8, "a whole cube, 64 MB");
    assert_eq!(single([1, 1, 9000, 9000], [1, 1, 3000, 3000]), 7, "9 MB each");
    assert_eq!(single([1, 1, 8192, 8192], [1, 1, 8192, 8192]), 1, "64 MiB");
    assert_eq!(single([1, 1, 8192, 8193], [1, 1, 8192, 8193]), 0, "more");

    let coarse = [[1, 1, 512, 512], [1, 1, 512, 512]];
    let two = |chunk| fetches(&[[[1, 9, 8192, 8192], chunk], coarse]);
    assert_eq!(two([1, 1, 512, 512]), (1, 2));
    assert_eq!(two([1, 1, 4096, 4096]), (1, 2), "16 MiB");
    assert_eq!(two([1, 2, 4096, 4096]), (1, 0), "more");
}

/// Three places say nearly the same as all of them. What is rare may be missing there, so a
/// full look has to follow.
#[test]
fn a_glance_is_soon_over() {
    let mut samples = Vec::new();
    for z in 0..40 {
        // One slice in the lower half is much brighter.
        let bright = if z == 9 { 7000.0 } else { 3000.0 };
        samples.extend(Slice::new(100.0, 10.0).cells(45, bright).samples);
    }
    let shape = [[1, 40, 512, 512], [1, 1, 512, 512]];
    let mut host = host(&[Level { shape, samples }], "uint16", json!({}));
    let glance = look(&mut host, Extent::Glance);
    assert_eq!(host.fetches.len(), 3);
    assert_window("glance", glance, [55.0, 90.0], [3000.0, 4000.0]);
    assert!(!glance.unwrap().is_final);
    let all = look(&mut host, Extent::Full);
    assert_window("all", all, [55.0, 90.0], [6000.0, 9500.0]);
    assert!(all.unwrap().is_final);
}

/// It may be on screen long before the server has computed a coarser level.
#[test]
fn a_glance_at_a_slice_asks_for_a_few_parts_of_it() {
    for thick in [1, 2] {
        let bright = |slice| if slice == 6 { 3000.0 } else { 40_000.0 };
        let slice = |i| Slice::new(100.0, 10.0).cells(45, bright(i)).samples;
        let samples = (0..8).flat_map(slice).collect();
        let fine = Level { shape: [[2, 4, 512, 512], [1, thick, 256, 256]], samples };
        let coarse = fine.averaged();
        let mut host = host(&[fine, coarse], "uint16", json!({}));
        let mut paths = BTreeSet::new();
        // Zoomed in, there is less of it.
        for (edge, parts) in [(256, 1), (512, 3)] {
            let part = in_sight(1, 0, [[0, 0, 2], [edge, edge, 3]]);
            let glance = look(&mut host, Extent::GlanceAt(part));
            assert_window("glance", glance, [55.0, 90.0], [2500.0, 4000.0]);
            assert!(!glance.unwrap().is_final);
            paths.extend(host.fetches.iter().map(|fetch| fetch.path.clone()));
            assert_eq!(paths.len(), parts, "{paths:?}");
        }
        let slice = format!("0/c/1/{}/", 2 / thick);
        assert!(paths.iter().all(|path| path.starts_with(&slice)), "{paths:?}");
    }
}

/// Most files have few chunks to look at. Then a glance is all there is to do.
#[test]
fn a_glance_at_little_is_final() {
    let flash = |t: u64| if (10..14).contains(&t) { 5000.0 } else { 500.0 };
    let samples = |[[times, ..], _]: Shape| -> Vec<f64> {
        (0..times).flat_map(|t| Slice::new(100.0, 10.0).cells(45, flash(t)).samples).collect()
    };
    for (shape, fetches) in [
        ([[3, 1, 512, 512], [1, 1, 512, 512]], 3),
        // All time points come together, so all of them are looked at.
        ([[48, 1, 512, 512], [48, 1, 512, 512]], 1),
    ] {
        let mut host = host(&[Level { shape, samples: samples(shape) }], "uint16", json!({}));
        let glance = look(&mut host, Extent::Glance);
        assert_eq!(host.fetches.len(), fetches);
        assert!(glance.is_some_and(|glance| glance.is_final), "{glance:?}");
        assert_eq!(glance, contrast(&mut host));
        assert_eq!(glance.unwrap().range.high > 4000.0, shape[0][0] == 48);
    }
}

/// While the server unpacks a series, its first time points can be seen already. A glance does not wait
/// for the others, and is not the last word on them.
#[test]
fn a_glance_looks_only_at_what_is_there() {
    let bright = |t: u64| if t < 2 { 500.0 } else { 3000.0 };
    let samples =
        (0..6).flat_map(|t| Slice::new(100.0, 10.0).cells(45, bright(t)).samples).collect();
    let level = [Level { shape: [[6, 1, 512, 512], [1, 1, 512, 512]], samples }];
    for (there, times, high) in [
        (0, vec![0], [500.0, 700.0]),
        (1, vec![0], [500.0, 700.0]),
        (2, vec![0, 1], [500.0, 700.0]),
        (6, vec![0, 2, 5], [3000.0, 4000.0]),
    ] {
        let facts = json!({"preparing": {"progress": 0.2, "times": there}});
        let mut host = host(&level, "uint16", facts);
        host.reader =
            Reader::new(host.reader.dataset, ReaderLimits { cache_bytes: 1 << 23, ..LIMITS });
        let glance = look(&mut host, Extent::Glance);
        assert_window(&format!("{there} are there"), glance, [55.0, 90.0], high);
        assert!(!glance.unwrap().is_final);
        let paths: Vec<_> = host.fetches.iter().map(|fetch| fetch.path.clone()).collect();
        assert_eq!(paths, times.iter().map(|t| format!("0/c/{t}/0/0/0")).collect::<Vec<_>>());
        let all = contrast(&mut host);
        assert_window("all", all, [55.0, 90.0], [3000.0, 4000.0]);
        assert!(all.unwrap().is_final);
        assert_eq!(host.fetches.len(), 6, "the full look waits for the others");
    }
}

/// If level 0 has large chunks, the averages have to do at first.
#[test]
fn a_glance_does_not_wait_for_a_large_chunk() {
    for (edge, is_final) in [(1024, true), (1088, false)] {
        let mut dice = Dice(3);
        let samples = (0..edge * edge).map(|_| num::count(dice.below(5000))).collect();
        let mut levels = vec![Level { shape: [[1, 1, edge, edge]; 2], samples }];
        for _ in 0..2 {
            levels.extend(levels.last().map(Level::averaged));
        }
        let mut host = host(&levels, "uint16", json!({}));
        host.reader =
            Reader::new(host.reader.dataset, ReaderLimits { cache_bytes: 1 << 23, ..LIMITS });
        let glance = look(&mut host, Extent::Glance).unwrap();
        assert_eq!(glance.is_final, is_final, "{edge}");
        let paths: Vec<_> = host.fetches.iter().map(|fetch| fetch.path.as_str()).collect();
        let expected = ["2/c/0/0/0/0", "0/c/0/0/0/0"];
        assert_eq!(paths, expected[..if is_final { 2 } else { 1 }]);
        assert!(contrast(&mut host).unwrap().is_final);
        assert_eq!(host.fetches.len(), 2, "what was seen at a glance is still there");
    }
}

/// Whoever waits for a part of the picture does not wait for what a full look may need.
#[test]
fn a_full_look_leaves_room_for_others() {
    let shape = [[1, 100, 64, 64], [1, 1, 64, 64]];
    let limits = ReaderLimits { fetches: 24, ..LIMITS };
    let mut host = Host::open(&document(&[shape], "uint8", json!({})), BTreeMap::new(), limits);
    host.reader.contrast(1, 0, Extent::Full);
    host.work();
    assert_eq!(host.waiting.len(), 4);
    host.reader.contrast(2, 0, Extent::Glance);
    host.work();
    assert_eq!(host.waiting.len(), 7);
    let column = |z| request([4, 4, 0], [1, 1, 10], [0, 0, z, 0, 0]);
    host.reader.read(3, LOOK_RANK, column(4));
    host.work();
    assert_eq!(host.waiting.len(), 17, "whoever wants to see something may have all others");
    host.reader.read(4, 3, column(6));
    host.work();
    assert_eq!(host.waiting.len(), 24, "even if that is less urgent");
    while host.finished.iter().all(|(job, _)| *job != 4) {
        host.answer(0);
        host.work();
    }
    assert!(host.waiting.len() <= 4, "{:?}", host.waiting);
    host.finish();
    assert_eq!(host.finished.len(), 4);
}

#[test]
fn what_is_in_sight_goes_before_a_full_look() {
    let shape = [[1, 100, 64, 64], [1, 1, 64, 64]];
    let limits = ReaderLimits { fetches: 1, ..LIMITS };
    let mut host = Host::open(&document(&[shape], "uint8", json!({})), BTreeMap::new(), limits);
    host.reader.contrast(1, 0, Extent::Full);
    host.work();
    // It has begun. The rank is that of `Urgency::Wanted` in `lens-plan`.
    host.reader.read(2, 1, request([4, 4, 0], [1; 3], [0, 0, 77, 0, 0]));
    host.answer(0);
    host.work();
    assert_eq!(host.waiting[0].path, "0/c/0/77/0/0");
}

#[test]
fn the_order_of_answers_does_not_matter() {
    let shape = [[3, 8, 128, 128], [1, 1, 64, 64]];
    let mut dice = Dice(5);
    let samples = (0..3 * 8 * 128 * 128).map(|_| num::count(dice.below(5000))).collect();
    let fine = Level { shape, samples };
    let levels = [fine.averaged()];
    let levels = [fine].into_iter().chain(levels).collect::<Vec<_>>();
    let expected = contrast(&mut host(&levels, "uint16", json!({}))).unwrap();
    for seed in 0..5 {
        let mut dice = Dice(seed);
        let mut host = host(&levels, "uint16", json!({}));
        host.reader.contrast(7, 0, Extent::Full);
        host.work();
        while !host.waiting.is_empty() {
            host.answer(at(dice.below(host.waiting.len() as u64)));
            host.work();
        }
        assert_eq!(host.finished, [(7, Ok(Answer::Contrast(Some(expected))))]);
    }
}

#[test]
fn a_contrast_can_be_withdrawn_and_can_fail() {
    let levels = Slice::new(100.0, 10.0).levels();
    for is_withdrawn in [true, false] {
        let mut host = host(&levels, "uint16", json!({}));
        host.reader.contrast(7, 0, Extent::Full);
        host.work();
        while !host.waiting[0].path.starts_with("0/") {
            host.answer(0);
            host.work();
        }
        // This is the second look.
        assert!(host.finished.is_empty() && host.waiting.len() == 1);
        if is_withdrawn {
            host.reader.cancel(7);
        } else {
            let fetch = host.waiting.remove(0);
            host.reader.fetched(fetch.id, Fetched::Failed(Failure::Offline));
        }
        host.work();
        assert!(host.waiting.is_empty() && host.reader.tasks.is_empty());
        let failures: Vec<_> = host
            .finished
            .iter()
            .map(|(_, answer)| answer.as_ref().unwrap_err().failure())
            .collect();
        assert_eq!(failures, if is_withdrawn { vec![] } else { vec![Failure::Offline] });
    }
}

/// In a colour picture nothing but black is black, however bright its darkest place is. Its
/// colours have windows of their own here. Whoever shows them takes one that holds all three.
#[test]
fn the_window_of_a_colour_begins_at_black() {
    const COLORS: [(f64, f64); 3] = [(300.0, 3900.0), (250.0, 1500.0), (200.0, 2500.0)];
    // The last colour is the same everywhere.
    const EVEN: f64 = 7000.0;
    let mut colors: Vec<_> = COLORS
        .iter()
        .map(|&(dark, bright)| Slice::new(dark, 10.0).cells(45, bright).levels())
        .collect();
    colors.push(Slice::new(EVEN, 0.0).levels());
    let levels: Vec<Level> = (0..colors[0].len())
        .map(|level| {
            let [[_, z, y, x], chunk] = colors[0][level].shape;
            let samples = colors.iter().flat_map(|levels| levels[level].samples.clone());
            Level { shape: [[4, z, y, x], chunk], samples: samples.collect() }
        })
        .collect();
    let shapes: Vec<Shape> = levels.iter().map(|level| level.shape).collect();
    let store = || levels.iter().enumerate().flat_map(|(i, level)| level.store(i, "uint16"));
    for semantics in ["rgb", "intensity"] {
        let ultra = json!({"semantics": semantics});
        let mut document = document(&shapes, "uint16", ultra);
        make_channels(&mut document, TIME);
        let mut host = Host::open(&document, store().collect(), LIMITS);
        for (color, (dark, bright)) in (0..).zip(COLORS) {
            host.reader.contrast(color.into(), color, Extent::Full);
            host.finish();
            let Some((_, Ok(Answer::Contrast(found)))) = host.finished.pop() else { panic!() };
            let name = format!("{semantics} {color}");
            let low = if semantics == "rgb" { [0.0; 2] } else { [dark - 40.0, dark - 10.0] };
            let Contrast { window, range, .. } = found.expect(&name);
            assert!(low[0] <= window.low && window.low <= low[1], "{name}: {window:?}");
            assert!(bright <= window.high && window.high <= 1.4 * bright, "{name}: {window:?}");
            assert!(range.low > 100.0, "{name}: what was seen is {range:?}");
        }
        host.reader.contrast(9, 3, Extent::Full);
        host.finish();
        let Some((_, Ok(Answer::Contrast(found)))) = host.finished.pop() else { panic!() };
        let found = found.map(|found| (found.window, found.range));
        let expected = (Window::new(0.0, EVEN), Window::new(EVEN, EVEN));
        assert_eq!(found, (semantics == "rgb").then_some(expected), "{semantics}");
    }
}

/// One picture in 8 bits is a photograph and shown as it is. Several, behind each other or one
/// after the other, are measurements, and may be as dark as those with more bits.
#[test]
fn stacks_and_series_in_colour_have_a_window_with_8_bits_too() {
    const BRIGHTEST: [f64; 3] = [40.0, 20.0, 0.0];
    let (row, plane) = (64, 64 * 64);
    for (axis, count, is_measured) in [(TIME, 2, true), (DEPTH, 2, true), (TIME, 1, false)] {
        // The channels are along the axis that becomes theirs, and `count` along the other.
        let size = if axis == TIME { [3, count, row, row] } else { [count, 3, row, row] };
        let samples = positions(&[size[0], size[1]]).flat_map(|place| {
            let color = at(if axis == TIME { place[0] } else { place[1] });
            (0..plane).map(move |i| BRIGHTEST[color] * num::count(i) / num::count(plane - 1))
        });
        let level = Level { shape: [size, [1, 1, row, row]], samples: samples.collect() };
        let mut document = document(&[level.shape], "uint8", json!({"semantics": "rgb"}));
        make_channels(&mut document, axis);
        let mut host = Host::open(&document, level.store(0, "uint8").collect(), LIMITS);
        for (color, brightest) in (0..).zip(BRIGHTEST) {
            host.reader.contrast(color.into(), color, Extent::Full);
            host.finish();
            let Some((_, Ok(Answer::Contrast(found)))) = host.finished.pop() else { panic!() };
            let name = format!("{count} along the other axis, {axis}, colour {color}");
            if is_measured && brightest > 0.0 {
                let Contrast { window, range, .. } = found.expect(&name);
                assert_eq!(window.low, 0.0, "{name}");
                assert!((0.9 * brightest..=brightest).contains(&window.high), "{name}: {window:?}");
                assert_eq!(range, Window::new(0.0, brightest), "{name}");
            } else {
                assert_eq!(found, None, "{name}");
            }
        }
        assert_eq!(host.fetches.is_empty(), !is_measured);
    }
}

#[test]
fn labels_and_photographs_have_no_contrast() {
    let model = Model {
        axes: vec!['c', 'y', 'x'],
        shape: vec![3, 64, 64],
        chunk: vec![1; 3],
        ..plane(None)
    };
    for semantics in ["labels", "rgb"] {
        let mut document = Model { data_type: "uint8", ..plane(None) }.document();
        if semantics == "rgb" {
            document =
                Model { data_type: "uint8", order: vec![0, 1, 2], ..model.clone() }.document();
        }
        document.ultra = serde_json::from_value(json!({"semantics": semantics})).unwrap();
        let mut host = Host::open(&document, BTreeMap::new(), LIMITS);
        assert_eq!(contrast(&mut host), None);
        assert_eq!(host.fetches.len(), 0);
        host.reader.contrast(7, 3, Extent::Full);
        host.finish();
        assert_eq!(host.finished, [(7, Err(ReadError::Outside))]);
    }
}

/// Only every n-th sample may be taken. What is found is a sample of the data and where it is.
#[test]
fn a_look_finds_the_place_of_a_code() {
    let size = [2, 6, 40, 60];
    // Each sample says its number.
    let samples = (0..size.iter().product::<u64>()).map(num::count).collect();
    let level = Level { shape: [size, [1, 3, 20, 30]], samples };
    let host = host(&[level], "uint16", json!({}));
    let (grid, info) = (&host.reader.grids[0], host.reader.dataset().info());
    for (wanted, step) in [(20_000, 1), (6000, 3), (1000, 15)] {
        let chunks = grid.chunks(&grid.all(1, 0));
        let (needed, mut look) =
            Look::new(grid, &grid.all(1, 0), chunks.iter().map(|&c| (c, 1)), wanted);
        for chunk in needed {
            let [t, _, z, y, x] = chunk.index;
            let bytes = &host.store[&format!("0/c/{t}/{z}/{y}/{x}")];
            let data_type = host.reader.dataset.arrays[0].meta.data_type;
            look.add(&Samples { info, grid, chunk, data_type, bytes, is_fill: false });
        }
        let places = look.places(&[]);
        let mut seen = 0;
        for place in &places {
            for Sample { code, at: [t, c, z, y, x] } in [place.dark, place.bright].iter().flatten()
            {
                assert_eq!((*c, *code), (0, f64::from(((t * 6 + z) * 40 + y) * 60 + x)));
                let at = UVec3::new(*x, *y, *z);
                assert!(
                    place.from.cmple(at).all() && at.cmplt(place.to).all(),
                    "{at} in {place:?}"
                );
                seen += 1;
            }
        }
        assert!(seen > 14_400 / step / 64 && look.codes().flatten().count() <= 14_400 / step + 8);
        // Those that touch each other know it.
        for (i, place) in places.iter().enumerate() {
            assert!(place.near.contains(&i) && place.near.len() <= 27);
            assert!(place.near.iter().all(|&near| places[near].near.contains(&i)));
        }
        // They know the averages over them, too. A sample reaches half of the way to the next one.
        for (scale, offset) in [([2, 2, 1], [0.5, 0.5, 0.0]), ([4, 4, 2], [0.0, 0.0, 0.0])] {
            let scale = UVec3::from(scale);
            let size = UVec3::new(60, 40, 6) / scale;
            let level = LevelGeometry { size, scale: scale.as_dvec3(), offset: offset.into() };
            let base = LevelGeometry::base(UVec3::new(60, 40, 6));
            let is_near = |place: &Place, at: UVec3, axis: usize| {
                let far = |sample| (f64::from(sample) - level.to_base(at.as_dvec3())[axis]).abs();
                (place.from[axis]..place.to[axis]).any(|n| 2.0 * far(n) < level.scale[axis] + 1.0)
            };
            for at in positions(&[2, size.z.into(), size.y.into(), size.x.into()]) {
                let [t, z, y, x] = [0, 1, 2, 3].map(|i| u32::try_from(at[i]).unwrap());
                for place in &places {
                    let is_near = |axis| is_near(place, UVec3::new(x, y, z), axis);
                    let is_under = t == place.time && (0..3).all(is_near);
                    // Also if rounding has moved the average: pixel sizes and a stage are no round
                    // numbers.
                    for moved in [-1e-9, 0.0, 1e-9] {
                        let level = LevelGeometry { offset: level.offset + moved, ..level };
                        let covers = reach([t, 0, z, y, x], &level, &base);
                        assert_eq!(place.is_under(t, covers), is_under, "{at:?}, {moved}");
                    }
                }
            }
        }
    }
}

/// Averages say where something is, and full resolution how bright it is.
#[test]
fn the_second_look_goes_to_where_the_window_ends() {
    let mut dice = Dice(11);
    for _ in 0..4 {
        // In the middle of some chunk of 10 × 64 × 64 samples.
        let chunk = [(); 3].map(|()| dice.below(4));
        let [z, y, x] = [0, 1, 2].map(|i| at(chunk[i]) * [10, 64, 64][i] + [5, 32, 32][i]);
        let mut samples = vec![100.0; 40 * 256 * 256];
        for (i, sample) in samples.iter_mut().enumerate() {
            let place = [i / 65_536, i / 256 % 256, i % 256];
            let far = place[1].abs_diff(y).pow(2) + place[2].abs_diff(x).pow(2);
            *sample +=
                if place[0].abs_diff(z) < 2 && far < 200 { 900.0 } else { dice.within(0.0, 9.0) };
        }
        let fine = Level { shape: [[1, 40, 256, 256], [1, 10, 64, 64]], samples };
        let levels = [fine.averaged()];
        let levels = [fine].into_iter().chain(levels).collect::<Vec<_>>();
        let mut host = host(&levels, "uint16", json!({}));
        assert_eq!(contrast(&mut host).unwrap().window.high, 1000.0);
        let [z, y, x] = chunk;
        assert_eq!(host.fetches.last().unwrap().path, format!("0/c/0/{z}/{y}/{x}"));
    }
}

/// Broken pixels, or holes that somebody has filled with one number, are in every place. The other
/// samples say what is usual.
#[test]
fn single_samples_everywhere_do_not_stretch_the_window() {
    let share = |share: f64| at(num::ceil_u32(share * num::count((SIZE * SIZE) as u64)).into());
    // The smallest chunk has only 64 places, and a few cells in them.
    for chunk in [512, 128, 64] {
        for spoilt in [0.0, 0.01, 0.03, 0.045] {
            let name = format!("{spoilt} of all in chunks of {chunk}");
            let find = |slice: Slice, value: f64| {
                let levels = slice.broken(share(spoilt), value).in_chunks(chunk);
                contrast(&mut host(&levels, "uint16", json!({})))
            };
            let cells = Slice::new(100.0, 10.0).cells(300, 3000.0);
            let found = find(cells, 65_535.0);
            assert_window(&name, found, [55.0, 90.0], [3000.0, 4000.0]);
            // They were seen all the same.
            assert_eq!(found.unwrap().range.high > 65_000.0, spoilt > 0.0);
            let cells = Slice::new(3000.0, 60.0).cells(300, 9000.0);
            assert_window(&name, find(cells, 0.0), [2750.0, 2900.0], [9000.0, 12_000.0]);
        }
    }
}

/// An average of 8 × 8 samples does not say that one of them was broken, and nearly every one has
/// some.
#[test]
fn averages_do_not_hide_that_samples_were_broken() {
    const WIDE: u64 = 2048;
    let mut dice = Dice(9);
    let mut samples: Vec<f64> = (0..WIDE * WIDE).map(|_| dice.within(80.0, 120.0)).collect();
    for _ in 0..700 {
        let [cx, cy] = [(); 2].map(|()| dice.between(12, WIDE - 12));
        for (x, y) in (cy - 8..=cy + 8).flat_map(|y| (cx - 8..=cx + 8).map(move |x| (x, y))) {
            if x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2) <= 64 {
                samples[at(y * WIDE + x)] = dice.within(2800.0, 3200.0);
            }
        }
    }
    for _ in 0..WIDE * WIDE * 3 / 100 {
        samples[at(dice.below(WIDE * WIDE))] = 65_535.0;
    }
    let mut levels = vec![Level { shape: [[1, 1, WIDE, WIDE], [1, 1, 512, 512]], samples }];
    for _ in 0..3 {
        levels.extend(levels.last().map(Level::averaged));
    }
    let found = contrast(&mut host(&levels, "uint16", json!({})));
    assert_window("3 of 100", found, [70.0, 90.0], [3000.0, 3500.0]);
}

/// Pores in a solid, filled with the smallest number. No place of the overview is free of them, and
/// at their edges it has averages of both.
#[test]
fn averages_with_a_part_of_a_hole_do_not_stretch_the_window() {
    const STACK: [u64; 3] = [32, 256, 256];
    let count: u64 = STACK.iter().product();
    for share in [3, 6] {
        let mut dice = Dice(2);
        let mut noise = || (0..4).map(|_| dice.within(-5.0, 5.0)).sum::<f64>();
        let mut samples: Vec<f64> = (0..count).map(|_| 40.0 + noise()).collect();
        // Balls of 123 samples, 7 of them across.
        for _ in 0..share * count / 100 / 123 {
            let first = STACK.map(|size| dice.below(size - 6));
            for inside in positions(&[7; 3]) {
                if inside.iter().map(|i| i.abs_diff(3).pow(2)).sum::<u64>() <= 9 {
                    let index = |n, axis: usize| n * STACK[axis] + first[axis] + inside[axis];
                    samples[at((0..3).fold(0, index))] = -1024.0;
                }
            }
        }
        let fine = Level { shape: [[1, 32, 256, 256], [1, 16, 64, 64]], samples };
        let coarse = fine.averaged();
        let found = contrast(&mut host(&[fine, coarse], "int16", json!({})));
        assert_window(&format!("{share} of 100"), found, [20.0, 30.0], [50.0, 60.0]);
    }
}

/// What is really as bright as this has an edge, or is all there is.
#[test]
fn bright_spots_everywhere_are_measurements() {
    // One of 36 samples, or 4 of 144, regularly.
    let dots = |every: usize, across: usize, dot: f64, ground: f64| {
        let mut slice = Slice::new(ground, 0.0);
        slice.paint(|x, y| x % every < across && y % every < across, |_| dot);
        slice
    };
    for (every, across) in [(6, 1), (12, 2), (24, 4)] {
        for (name, dot, ground) in [("dots", 255.0, 0.0), ("holes", 0.0, 255.0)] {
            let levels = dots(every, across, dot, ground).levels();
            let window = contrast(&mut host(&levels, "uint8", json!({}))).unwrap().window;
            assert_eq!(window, Window::new(0.0, 255.0), "{name} of {across} in {every}");
        }
    }
    for (every, width) in [(12_usize, 1.0), (24, 2.0)] {
        let mut slice = Slice::new(1000.0, 30.0);
        for (i, sample) in slice.samples.iter_mut().enumerate() {
            let off = |i: usize| num::count((i % every) as u64) - num::count(every as u64) / 2.0;
            let far = off(i % SIZE).powi(2) + off(i / SIZE).powi(2);
            let light: f64 = 130_000.0 * (-far / (2.0 * width * width)).exp();
            *sample = (*sample + light).min(65_535.0);
        }
        let found = contrast(&mut host(&slice.levels(), "uint16", json!({})));
        assert_window("spots", found, [0.0, 1000.0], [65_535.0; 2]);
    }
}

/// Everything between two corners of level 0, drawn from this level.
pub(super) fn in_sight(time: u32, level: u32, ends: [[u32; 3]; 2]) -> InSight {
    InSight { time, level, ends: ends.map(UVec3::from) }
}

pub(super) fn sight(time: u32, level: u32, ends: [[u32; 3]; 2]) -> Extent {
    Extent::Sight(in_sight(time, level, ends))
}

/// This is what it is for. No single window shows the cells in all of these slices.
#[test]
fn a_window_for_what_is_in_sight_leaves_out_the_rest() {
    let cells = [[300.0, 600.0, 30_000.0], [500.0, 1000.0, 50_000.0]];
    let slices = cells.as_flattened().iter();
    let samples = slices.flat_map(|&cells| Slice::new(100.0, 10.0).cells(45, cells).samples);
    let shape = [[2, 3, 512, 512], [1, 1, 512, 512]];
    let mut host = host(&[Level { shape, samples: samples.collect() }], "uint16", json!({}));
    for (time, cells) in (0..).zip(cells) {
        for (z, cells) in (0..).zip(cells) {
            let found = look(&mut host, sight(time, 0, [[0, 0, z], [512, 512, z + 1]]));
            let name = format!("slice {z} at {time}");
            assert_window(&name, found, [55.0, 90.0], [cells, 1.6 * cells]);
            assert!(found.unwrap().is_final, "{name}");
        }
        // Of slices that are shown as one, all count.
        let found = look(&mut host, sight(time, 0, [[0, 0, 0], [512, 512, 2]]));
        assert_window("two slices", found, [55.0, 90.0], [cells[1], 1.6 * cells[1]]);
    }
}

/// The same within a slice, wherever chunks begin, and only from what is drawn or coarser.
#[test]
fn what_is_beside_the_picture_does_not_count() {
    // Bright from the 300th column on.
    let mut slice = Slice::new(100.0, 10.0).cells(60, 1000.0);
    slice.paint(|x, _| x >= 300, |noise| 40_000.0 + 1000.0 * noise);
    for chunk in [512, 128, 64] {
        let levels = Slice { samples: slice.samples.clone(), dice: Dice(1) }.in_chunks(chunk);
        for level in [0, 1] {
            let mut host = host(&levels, "uint16", json!({}));
            let found = look(&mut host, sight(0, level, [[20, 30, 0], [300, 500, 1]]));
            let name = format!("level {level} in chunks of {chunk}");
            assert_window(&name, found, [55.0, 90.0], [600.0, 1500.0]);
            let range = found.unwrap().range;
            assert!(range.high < 1500.0, "{name}: {range:?}");
            let is_finer = |fetch: &Fetch| level == 1 && fetch.path.starts_with("0/");
            assert!(!host.fetches.iter().any(is_finer), "{name}: {:?}", host.fetches);
            // Beside it is what is bright.
            let found = look(&mut host, sight(0, level, [[300, 30, 0], [512, 500, 1]]));
            assert_window(&name, found, [35_000.0, 39_000.0], [41_000.0, 46_000.0]);
        }
    }
}

/// If all of it is in sight there is nothing to choose.
#[test]
fn a_window_for_all_there_is_is_the_automatic_one() {
    for chunk in [512, 128] {
        let levels = Slice::new(100.0, 10.0).tissue(200).cells(45, 9000.0).in_chunks(chunk);
        let mut host = host(&levels, "uint16", json!({}));
        let all = contrast(&mut host).unwrap();
        let all = Some(Contrast { looks_like_labels: None, ..all });
        assert_eq!(look(&mut host, sight(0, 0, [[0; 3], [512, 512, 1]])), all);
        assert_eq!(look(&mut host, sight(0, 0, [[0; 3], [u32::MAX; 3]])), all, "and no more");
    }
}

#[test]
fn where_nothing_is_there_is_no_window_for_what_is_in_sight() {
    let levels = Slice::new(100.0, 10.0).cells(45, 3000.0).levels();
    let mut host = host(&levels, "uint16", json!({}));
    let last = u32::try_from(levels.len()).unwrap();
    for (name, part) in [
        ("beside it", in_sight(0, 0, [[512, 0, 0], [600, 512, 1]])),
        ("no samples", in_sight(0, 0, [[40, 40, 0], [40, 90, 1]])),
        ("none within a coarse one", in_sight(0, 1, [[41, 40, 0], [41, 90, 1]])),
        ("the wrong way round", in_sight(0, 0, [[90, 40, 0], [40, 90, 1]])),
        ("no such time point", in_sight(1, 0, [[0; 3], [512, 512, 1]])),
        ("nor this one", in_sight(u32::MAX, 0, [[0; 3], [512, 512, 1]])),
        ("no such level", in_sight(0, last, [[0; 3], [512, 512, 1]])),
        ("no such level at all", in_sight(0, u32::MAX, [[0; 3], [512, 512, 1]])),
    ] {
        for extent in [Extent::Sight(part), Extent::GlanceAt(part)] {
            assert_eq!(look(&mut host, extent), None, "{name}");
        }
    }
    assert!(host.fetches.is_empty());
}

/// Somebody has pressed something and waits.
#[test]
fn a_window_for_what_is_in_sight_needs_few_chunks() {
    let shapes = [[[1, 400, 4096, 4096], [1, 1, 64, 64]], [[1, 400, 2048, 2048], [1, 1, 64, 64]]];
    for (level, ends, most) in [
        (0, [[0; 3], [4096, 4096, 400]], 26),
        (1, [[0; 3], [4096, 4096, 1]], 24),
        (0, [[1000, 1000, 7], [1064, 1064, 8]], 4),
        // There is nothing in it, though half of a sample of the next level is.
        (0, [[41, 0, 0], [41, 4096, 400]], 0),
    ] {
        let store = BTreeMap::new();
        let mut host = Host::open(&document(&shapes, "uint8", json!({})), store, LIMITS);
        assert_eq!(look(&mut host, sight(0, level, ends)), None, "all of it is empty");
        assert!(host.fetches.len() <= most, "{level} {ends:?}: {}", host.fetches.len());
    }
}

/// The interface leaves a slice in which there is nothing, and shows a volume that is bright outside
/// in another way.
#[test]
fn a_contrast_says_where_something_is_and_what_is_outside() {
    // Samples differ in a box, and in the slices that it is in.
    let stack = |ground: f64| {
        let sample = move |i: u32| {
            let [x, y, z] = [i % 128, i / 128 % 128, i / (128 * 128)];
            let is_in = (10..30).contains(&x) && (80..110).contains(&y) && (26..34).contains(&z);
            if is_in { 100.0 + f64::from(i % 7) } else { ground }
        };
        let samples = (0..40 * 128 * 128).map(sample).collect();
        [Level { shape: [[1, 40, 128, 128], [1, 1, 128, 128]], samples }]
    };
    let places = |levels: &[Level], ultra: serde_json::Value| {
        let found = contrast(&mut host(levels, "uint16", ultra)).unwrap();
        (found.middle, found.outside)
    };
    // It looks at 24 of the 40 slices. Of these the box is in 27, 29, 30 and 32.
    let middle = Some(UVec3::new(20, 95, 30));
    assert_eq!(places(&stack(7.0), json!({})), (middle, Some(7.0)));
    let doubled = json!({"channels": [{"slope": 2, "intercept": -5}]});
    assert_eq!(places(&stack(900.0), doubled), (middle, Some(1795.0)));
    assert_eq!(places(&stack(7.0), json!({"no_data": 7})), (middle, None));

    // Of five samples so many have no value, and one is bright.
    let gaps = |without: u32| {
        let sample = move |i: u32| match i % 5 {
            4 => 900.0,
            i if i < without => 0.0,
            _ => 7.0,
        };
        let samples = (0..40 * 128 * 128).map(sample).collect();
        [Level { shape: [[1, 40, 128, 128], [1, 1, 128, 128]], samples }]
    };
    assert_eq!(places(&gaps(2), json!({"no_data": 0})).1, Some(7.0));
    assert_eq!(places(&gaps(3), json!({"no_data": 0})).1, None);

    // A sample of the overview stands for two times two.
    let mut slice = Slice::new(50.0, 0.0);
    slice.paint(|x, y| (200..300).contains(&x) && (100..140).contains(&y), |n| 500.0 + 20.0 * n);
    let found = places(&slice.levels(), json!({}));
    assert_eq!(found, (Some(UVec3::new(251, 121, 0)), Some(50.0)));

    // Each slice may be the same all over, at the first time point or always.
    let sample = |i: u32| if i < 8 * 128 * 128 { 7.0 } else { f64::from(i % 9) };
    let samples = (0..2 * 8 * 128 * 128).map(sample).collect();
    let series = [Level { shape: [[2, 8, 128, 128], [1, 1, 128, 128]], samples }];
    assert_eq!(places(&series, json!({})).0, None);
    let mut document = document(&[series[0].shape], "uint16", json!({}));
    let group = document.metadata.get_mut("zarr.json").unwrap();
    let begins_later = r#""omero":{"rdefs":{"defaultT":1}},"multiscales":"#;
    *group = group.replace(r#""multiscales":"#, begins_later);
    let store = series[0].store(0, "uint16").collect();
    let later = contrast(&mut Host::open(&document, store, LIMITS)).unwrap();
    assert_eq!(later.middle, Some(UVec3::new(64, 64, 4)));
    let samples = (0..8 * 128 * 128).map(|i: u32| f64::from(i / (128 * 128))).collect();
    let steps = [Level { shape: [[1, 8, 128, 128], [1, 1, 128, 128]], samples }];
    assert_eq!(places(&steps, json!({})).0, None);
}

/// Who waits for the first picture does not wait for this.
#[test]
fn a_glance_does_not_say_where_something_is() {
    let levels = Slice::new(100.0, 10.0).cells(45, 3000.0).levels();
    let glance = look(&mut host(&levels, "uint16", json!({})), Extent::Glance).unwrap();
    assert_eq!((glance.is_final, glance.middle, glance.outside), (false, None, None));
}
