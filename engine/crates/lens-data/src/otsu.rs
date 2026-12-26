//! The threshold that divides the samples of a channel best in two, at one time point.
//!
//! It is Otsu's. The previous viewer has it too, and what one of the two saves with a file the other
//! one shows. So both take the same samples, count them in the same 256 bins and come to the same
//! number: `imaging/scalar_semantics.py` of the Python worker. The samples are from up to 32
//! slices, in large ones from five boxes, and of all these about a million are compared.
//!
//! In a large file more would have to be loaded for that than anybody waits for. There the previous
//! viewer has no threshold at all. Here the samples are then from chunks that are spread evenly, like
//! those for the contrast. They are never from a coarser level: averages lie between the two parts, and
//! the threshold would move with them.

use std::{collections::BTreeSet, ops::Range};

use lens_core::{Axis, histogram::Histogram, num};
use serde::{Deserialize, Serialize};

use crate::{
    chunk::Samples,
    grid::{ChunkId, Grid, Region},
    look::{AFFORDABLE, several},
    probe::Number,
    zarr::DataType,
};

/// The most slices, and the most bytes that the samples in all of them have.
const SLICES: u32 = 32;
const BYTES: u64 = 32 << 20;
/// No more samples than this are compared.
const SAMPLES: u32 = 1 << 20;
/// The usual places may be in this many chunks. Each of them may be a fetch.
const CHUNKS: u64 = 256;
/// Where they are in more, only as many as this are looked at.
const SPREAD: u64 = 64;
const BINS: usize = 256;

/// Otsu's threshold of a channel at one time point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Otsu {
    /// A stored number and not a value. What lies above it is the brighter part.
    pub code: f64,
    /// How many samples were compared.
    pub samples: u32,
    /// The slices across z that they are from.
    pub planes: Vec<u32>,
    /// Whether these are all samples of the time point.
    pub is_exact: bool,
    /// Whether they are the ones that the previous viewer takes.
    pub is_usual: bool,
}

/// The samples to compare, as they arrive.
#[derive(Debug)]
pub(crate) struct Comparison {
    data_type: DataType,
    /// Boxes of samples in the order in which they are counted. Each lies in one slice.
    places: Vec<Region>,
    /// How many samples these have. Not all of them are compared.
    there: u32,
    is_exact: bool,
    is_usual: bool,
    codes: Vec<f64>,
}

impl Comparison {
    /// Says which chunks are needed. `None` if each of them is too large to be read only for this.
    pub(crate) fn new(
        grid: &Grid,
        data_type: DataType,
        time: u32,
        channel: u32,
    ) -> Option<(BTreeSet<ChunkId>, Self)> {
        let all = grid.all(time, channel);
        let mut places = usual_places(&all, data_type.size() as u64);
        let is_usual = are_affordable(grid, &places);
        if !is_usual {
            let count = several(grid, SPREAD, SPREAD);
            if count == 0 {
                return None;
            }
            let part = |(chunk, _)| middle(all.intersect(&grid.extent(chunk)));
            places = grid.spread(&all, &[time], count).into_iter().map(part).collect();
        }
        let chunks = chunks_of(grid, &places);
        let there: u64 = places.iter().map(Region::samples).sum();
        let there = u32::try_from(there).unwrap_or(u32::MAX);
        let is_exact = is_usual && u64::from(there) == all.samples() && there <= SAMPLES;
        let codes = Vec::new();
        Some((chunks, Self { data_type, places, there, is_exact, is_usual, codes }))
    }

    /// Takes from a chunk what is compared.
    pub(crate) fn add(&mut self, chunk: &Samples<'_>) {
        let extent = chunk.grid.extent(chunk.chunk);
        // Samples in the places before.
        let mut before = 0_u32;
        for place in &self.places {
            let [across, down] = [Axis::X, Axis::Y].map(|axis| place.along(axis));
            let part = place.intersect(&extent);
            if !part.is_empty() {
                let found = chunk.place(&part, Axis::ALL);
                let [dx, dy, _] = found.steps;
                let [xs, ys] = [Axis::X, Axis::Y].map(|axis| part.along(axis));
                for y in ys.clone() {
                    let row = before + (y - down.start) * (across.end - across.start);
                    let first = row + (xs.start - across.start);
                    for number in taken(first..first + (xs.end - xs.start), self.there) {
                        let at = found.first
                            + (y - ys.start) as usize * dy
                            + (number - first) as usize * dx;
                        let number = Number::read(chunk, at);
                        self.codes.extend(number.and_then(|number| number.value(chunk.info)));
                    }
                }
            }
            before += (down.end - down.start) * (across.end - across.start);
        }
    }

    /// `None` if no sample has a value.
    pub(crate) fn finish(self) -> Option<Otsu> {
        let code = threshold(&self.codes, self.data_type)?;
        let mut planes = Vec::new();
        self.places.iter().for_each(|place| insert(&mut planes, place.along(Axis::Z).start));
        Some(Otsu {
            code,
            samples: u32::try_from(self.codes.len()).unwrap_or(u32::MAX),
            planes,
            is_exact: self.is_exact,
            is_usual: self.is_usual,
        })
    }
}

/// The chunks in which these places are.
fn chunks_of(grid: &Grid, places: &[Region]) -> BTreeSet<ChunkId> {
    let mut chunks = BTreeSet::new();
    for place in places {
        chunks.extend(grid.chunks(place));
    }
    chunks
}

fn are_affordable(grid: &Grid, places: &[Region]) -> bool {
    // Tiny chunks may be so many that not even their numbers should be written down.
    if places.iter().any(|place| grid.chunks_at_once(place) > CHUNKS.into()) {
        return false;
    }
    let count = chunks_of(grid, places).len() as u64;
    count <= CHUNKS && count.saturating_mul(grid.chunk_bytes) <= AFFORDABLE
}

/// Puts a number in its place among others in ascending order, if it is not there yet.
fn insert(numbers: &mut Vec<u32>, number: u32) {
    if let Err(place) = numbers.binary_search(&number) {
        numbers.insert(place, number);
    }
}

/// Where the previous viewer takes its samples. `size` is that of one, in bytes.
fn usual_places(all: &Region, size: u64) -> Vec<Region> {
    let [depth, height, width] = [Axis::Z, Axis::Y, Axis::X].map(|axis| all.along(axis).end);
    let planes = usual_planes(depth);
    let most = (BYTES / (planes.len() as u64).max(1) / size.max(1)).max(1);
    let boxes = usual_boxes(width, height, most);
    let Region([time, channel, ..]) = all;
    let in_plane = |z: u32| {
        boxes.iter().map(move |[y, x]| {
            Region([time.clone(), channel.clone(), z..z + 1, y.clone(), x.clone()])
        })
    };
    planes.into_iter().flat_map(in_plane).collect()
}

/// The first slice, the one in the middle and the last one, and others in equal steps.
fn usual_planes(depth: u32) -> Vec<u32> {
    let last = depth.saturating_sub(1);
    let mut planes = Vec::new();
    [0, depth / 2, last].into_iter().for_each(|plane| insert(&mut planes, plane));
    let wanted = planes.len().max(depth.min(SLICES) as usize);
    // It is odd wherever something has to be rounded, so nothing lies in the middle.
    let steps = u64::from(depth.min(SLICES)).saturating_sub(1).max(1);
    for i in 0..=steps {
        if planes.len() >= wanted {
            break;
        }
        let plane = (i * u64::from(last) + steps / 2) / steps;
        insert(&mut planes, u32::try_from(plane).unwrap_or(last));
    }
    planes
}

/// The parts of a slice, along y and x: all of it if it has at most so many samples, else five
/// boxes. One is in the middle, because something small in an empty field is often there.
fn usual_boxes(width: u32, height: u32, most: u64) -> Vec<[Range<u32>; 2]> {
    if u64::from(width) * u64::from(height) <= most {
        return vec![[0..height, 0..width]];
    }
    let each = (most / 5).max(1);
    let limited = |size: u64, most: u32| u32::try_from(size).unwrap_or(u32::MAX).min(most).max(1);
    let across = limited(each.isqrt(), width);
    let down = limited(each / u64::from(across), height);
    let along = |size: u32, part: f64, length: u32| {
        let start = f64::from(size) * part - f64::from(length) / 2.0;
        let start = num::to_u32(num::floor_i32(start.round_ties_even())).min(size - length);
        start..start + length
    };
    [(0.5, 0.5), (0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75)]
        .map(|(y, x)| [along(height, y, down), along(width, x, across)])
        .to_vec()
}

/// The slice in the middle of what there is in a chunk.
fn middle(mut part: Region) -> Region {
    let [_, _, z, ..] = &mut part.0;
    let at = z.start + (z.end - z.start) / 2;
    *z = at..at + 1;
    part
}

/// Which of these samples are compared, if there are so many altogether. They are spread evenly, and
/// the last one is always among them.
fn taken(numbers: Range<u32>, there: u32) -> impl Iterator<Item = u32> {
    let end = there.saturating_sub(1);
    let last = there.min(SAMPLES).saturating_sub(1);
    let step = f64::from(end) / f64::from(last.max(1));
    let whole = |number: f64| num::to_u32(num::floor_i32(number));
    let number = move |i| if i == last { end } else { whole(f64::from(i) * step) };
    let first = whole(f64::from(numbers.start) / step).saturating_sub(1);
    let Range { start, end } = numbers;
    (first..=last).map(number).skip_while(move |&n| n < start).take_while(move |&n| n < end)
}

/// The number above which the brighter part of these codes begins. `None` if there are none.
fn threshold(codes: &[f64], data_type: DataType) -> Option<f64> {
    if codes.is_empty() {
        return None;
    }
    let bins = num::count(BINS as u64);
    let last_dark = |low, high| {
        let counted = Histogram::between(codes.iter().copied(), low, high, BINS)?;
        Some(divide(&counted.counts))
    };
    if matches!(data_type, DataType::Bool | DataType::U8) {
        // There is a bin for each number.
        return last_dark(0.0, bins);
    }
    let low = codes.iter().copied().fold(f64::INFINITY, f64::min);
    let high = codes.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if low >= high {
        return Some(low);
    }
    let edge = low + (high - low) * (last_dark(low, high)? + 1.0) / bins;
    // The bin ends before its edge. So the threshold is the largest number of this type that is smaller.
    Some(match data_type {
        DataType::F16 | DataType::F32 => {
            let near = num::narrow(edge);
            let first = if f64::from(near) < edge { near.next_up() } else { near };
            first.next_down().into()
        }
        DataType::F64 => edge.next_down(),
        _ => edge.ceil() - 1.0,
    })
}

/// The last bin of the darker part: where the averages of the two parts are farthest from each other,
/// counted with their sizes. Of several such bins it is the first.
fn divide(counts: &[u64]) -> f64 {
    let bins = || counts.iter().enumerate().map(|(i, &n)| (num::count(i as u64), num::count(n)));
    let all: f64 = bins().map(|(_, n)| n).sum();
    let sum: f64 = bins().map(|(bin, n)| bin * n).sum();
    let (mut below, mut sum_below) = (0.0, 0.0);
    let (mut best, mut at) = (-1.0, 0.0);
    for (bin, n) in bins() {
        below += n;
        sum_below += bin * n;
        let above = all - below;
        if below <= 0.0 {
            continue;
        }
        if above <= 0.0 {
            break;
        }
        let apart = sum_below / below - (sum - sum_below) / above;
        let between = below * above * (apart * apart);
        if between > best {
            (best, at) = (between, bin);
        }
    }
    at
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(codes: impl IntoIterator<Item = f64>, data_type: DataType) -> Option<f64> {
        threshold(&codes.into_iter().collect::<Vec<_>>(), data_type)
    }

    /// Some numbers from 0 to `most`, more of them near 0.
    fn squares(most: u32) -> impl Iterator<Item = f64> {
        (0..5000_u32).map(move |i| f64::from(i * i % (most + 1)))
    }

    #[test]
    fn otsu_finds_the_same_threshold_as_the_previous_viewer() {
        use DataType::{F32, I8, I16, U8, U16};
        // What `scalar_semantics.py` says to the same samples.
        let three = [vec![0.0; 7500], vec![120.0; 500], vec![255.0; 2000]].concat();
        assert_eq!(of(three, U8), Some(120.0));
        assert_eq!(of([0.0, 255.0, 0.0], U8), Some(0.0));
        assert_eq!(of([0.0, 0.0, 65535.0], U16), Some(255.0));
        assert_eq!(of([0.0, 1.0, 1.0], U16), Some(0.0));
        assert_eq!(of(squares(1008), U16), Some(503.0));
        assert_eq!(of(squares(1008).map(|code| code - 700.0), I16), Some(-197.0));
        assert_eq!(of(squares(250).map(|code| code - 120.0), I8), Some(5.0));
        let single = |bits| Some(f64::from(f32::from_bits(bits)));
        assert_eq!(of([0.0, 1.0], F32), single(0x3b7f_ffff));
        assert_eq!(of([-1.0, 1.0, 1.0], F32), single(0xbf7e_0001));
        let tenths = squares(1008).map(|code| f64::from(num::narrow(code * f64::from(0.1_f32))));
        assert_eq!(of(tenths, F32), single(0x4249_9999));
    }

    #[test]
    fn a_channel_without_any_difference_has_nothing_above_its_threshold() {
        assert_eq!(of([1310.0; 9], DataType::U16), Some(1310.0));
        assert_eq!(of([0.25; 9], DataType::F64), Some(0.25));
        // The previous viewer counts these from 0 on, and finds no better place.
        assert_eq!(of([7.0; 9], DataType::U8), Some(0.0));
        assert_eq!((of([], DataType::U8), of([], DataType::F32)), (None, None));
    }

    #[test]
    fn slices_are_chosen_like_those_of_the_previous_viewer() {
        let few = [1, 2, 3].map(usual_planes);
        assert_eq!(few, [vec![0], vec![0, 1], vec![0, 1, 2]]);
        assert_eq!(usual_planes(32), (0..32).collect::<Vec<_>>());
        assert_eq!(
            usual_planes(50),
            [
                0, 2, 3, 5, 6, 8, 9, 11, 13, 14, 16, 17, 19, 21, 22, 24, 25, 27, 28, 30, 32, 33,
                35, 36, 38, 40, 41, 43, 44, 46, 47, 49
            ]
        );
    }

    #[test]
    fn boxes_in_large_slices_are_chosen_like_those_of_the_previous_viewer() {
        assert_eq!(usual_boxes(1024, 512, 524_288), [[0..512, 0..1024]]);
        assert_eq!(
            usual_boxes(1001, 3003, 1_118_481),
            [
                [1265..1738, 264..736],
                [514..987, 14..486],
                [514..987, 515..987],
                [2016..2489, 14..486],
                [2016..2489, 515..987],
            ]
        );
        assert_eq!(usual_boxes(5913, 5679, 16_777_216)[0], [1924..3756, 2041..3872]);
    }

    #[test]
    fn a_million_samples_are_spread_over_all_of_them() {
        for there in [1, 9, SAMPLES, SAMPLES + 1, 3 * SAMPLES + 5, 32 << 20] {
            let all: Vec<u32> = taken(0..there, there).collect();
            assert_eq!(all.len(), there.min(SAMPLES) as usize);
            assert_eq!((all.first(), all.last()), (Some(&0), Some(&(there - 1))));
            // It does not matter in which pieces they are asked for.
            let pieces = (0..there.div_ceil(9999))
                .flat_map(|i| taken(9999 * i..(9999 * (i + 1)).min(there), there));
            assert!(pieces.eq(all.iter().copied()), "{there}");
        }
    }
}
