//! Looks at one channel in several places.

use std::collections::{BTreeMap, BTreeSet};

use lens_core::{
    Axis, LevelGeometry,
    glam::{DVec3, UVec3},
    num,
};

use crate::{
    chunk::Samples,
    grid::{ChunkId, Grid, Region},
    probe::Number,
};

/// Nobody waits for more plain data than this, in bytes.
pub(crate) const AFFORDABLE: u64 = 64 << 20;

/// How many chunks to look at: `wanted`, but at most `most`.
///
/// It takes at least nine to know what is in a level: all eight of a cube at one time point,
/// or three at each of three. Each of a few large chunks is a large part of the picture, and
/// what is only in the others would be missed. But all together are not larger than
/// [`AFFORDABLE`], and if one chunk is, there is nothing to look at.
pub(crate) fn several(grid: &Grid, wanted: u64, most: u64) -> u64 {
    wanted.max(9).min(most).min(AFFORDABLE / grid.chunk_bytes.max(1))
}

/// About how many places a look is divided into.
const PLACES: usize = 1024;
/// Smaller ones would hold hardly more than the samples that are left out.
const SMALLEST: usize = 64;

/// What there is in a small box of samples.
#[derive(Debug)]
pub(crate) struct Place {
    pub(crate) time: u32,
    /// Its first sample along x, y and z, and the one behind its last.
    pub(crate) from: UVec3,
    pub(crate) to: UVec3,
    /// The smallest and the largest code. NaN if no sample has a value.
    pub(crate) range: (f64, f64),
    /// The darkest and the brightest sample, once a hundredth was left out at each end, and at
    /// least one: a pixel may be broken. `None` if nothing is left, or if they do not count.
    pub(crate) dark: Option<Sample>,
    pub(crate) bright: Option<Sample>,
    /// The numbers of the places in the same chunk that touch this one, and its own.
    pub(crate) near: Vec<usize>,
}

impl Place {
    /// Whether something at this time point covers some of its samples.
    pub(crate) fn is_under(&self, time: u32, [from, to]: [DVec3; 2]) -> bool {
        // Without the edge, rounding would decide whether an average that only touches it has it.
        let begins_before = (from + num::EDGE).cmplt(self.to.as_dvec3()).all();
        time == self.time && begins_before && (to - num::EDGE).cmpgt(self.from.as_dvec3()).all()
    }
}

/// Where a sample of one level begins and ends in samples of another. It reaches half of the way to
/// its neighbours.
pub(crate) fn reach(
    [_, _, z, y, x]: [u32; 5],
    level: &LevelGeometry,
    other: &LevelGeometry,
) -> [DVec3; 2] {
    let at = UVec3::new(x, y, z).as_dvec3();
    [at, at + 1.0].map(|index| other.from_base(level.to_base(index - 0.5)) + 0.5)
}

/// One of the samples that were taken.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sample {
    pub(crate) code: f64,
    /// Time point, channel, z, y and x.
    pub(crate) at: [u32; 5],
}

/// Every n-th sample of one channel in some chunks.
#[derive(Debug, Default)]
pub(crate) struct Look {
    level: usize,
    /// Every how many-th sample is taken.
    step: usize,
    /// In the order in which they were asked for, whichever chunk arrives first.
    parts: Vec<Part>,
}

/// What there is of the channel in one chunk at one time point.
#[derive(Debug)]
struct Part {
    chunk: ChunkId,
    region: Region,
    /// In the order of z, y and x. NaN stands for a sample without a value.
    codes: Vec<f64>,
}

impl Look {
    /// Takes about `samples` samples of a region from all places together: chunks, each at one time
    /// point. Returns the chunks that are needed.
    pub(crate) fn new(
        grid: &Grid,
        region: &Region,
        places: impl IntoIterator<Item = (ChunkId, u32)>,
        samples: u64,
    ) -> (BTreeSet<ChunkId>, Self) {
        let part = |(chunk, time)| Part {
            chunk,
            region: region.at(time).intersect(&grid.extent(chunk)),
            codes: Vec::new(),
        };
        let parts: Vec<_> = places.into_iter().map(part).collect();
        let chunks = parts.iter().map(|part| part.chunk).collect();
        let there: u64 = parts.iter().map(|part| part.region.samples()).sum();
        // An odd step does not come by the same columns again in every row.
        let step = there.div_ceil(samples.max(1)) | 1;
        let step = usize::try_from(step).unwrap_or(usize::MAX);
        (chunks, Self { level: grid.level as usize, step, parts })
    }

    pub(crate) fn add(&mut self, chunk: &Samples<'_>) {
        for part in self.parts.iter_mut().filter(|part| part.chunk == chunk.chunk) {
            let [nx, ny, nz] = Axis::ALL.map(|axis| part.region.along(axis).len());
            let place = chunk.place(&part.region, Axis::ALL);
            let [dx, dy, dz] = place.steps;
            let code = |i: usize| {
                let (x, y, z) = (i % nx, i / nx % ny, i / (nx * ny));
                let number = Number::read(chunk, place.first + z * dz + y * dy + x * dx)?;
                number.value(chunk.info)
            };
            let taken = (0..nx * ny * nz).step_by(self.step);
            part.codes = taken.map(|i| code(i).unwrap_or(f64::NAN)).collect();
        }
    }

    /// The codes that were found in each place. NaN stands for samples without a value.
    pub(crate) fn codes(&self) -> impl Iterator<Item = &[f64]> + Clone {
        self.parts.iter().map(|part| part.codes.as_slice())
    }

    /// The level it looks at.
    pub(crate) const fn level(&self) -> usize {
        self.level
    }

    /// Divides each chunk into places of the same size. Samples with one of these codes are left out.
    pub(crate) fn places(&self, without: &[f64]) -> Vec<Place> {
        let all: usize = self.codes().map(<[f64]>::len).sum();
        let samples = (all / PLACES).max(SMALLEST).saturating_mul(self.step);
        let mut places = Vec::new();
        for part in &self.parts {
            part.divide(samples as u64, self.step, without, &mut places);
        }
        places
    }

    /// The slices across x, y and z in the middle of all in which samples differ, at the time point
    /// nearest to this one.
    pub(crate) fn middle(&self, time: u32) -> Option<UVec3> {
        let times = self.parts.iter().map(Part::time);
        let time = times.min_by_key(|there| there.abs_diff(time))?;
        let across = |axis: usize| {
            let mut slices: BTreeMap<u32, Option<(f64, f64)>> = BTreeMap::new();
            for part in self.parts.iter().filter(|part| part.time() == time) {
                let (first, size) = part.extent();
                // It takes two samples to differ. So a chunk has fewer such slices than samples.
                let mut ranges = vec![None; part.codes.len().min(size[axis] as usize)];
                for (i, &code) in part.codes.iter().enumerate().filter(|(_, code)| !code.is_nan()) {
                    let slice = position(i * self.step, size)[axis] as usize;
                    if let Some(range) = ranges.get_mut(slice) {
                        *range = hull(*range, Some((code, code)));
                    }
                }
                for (slice, range) in (first[axis]..).zip(ranges) {
                    let all = slices.entry(slice).or_default();
                    *all = hull(*all, range);
                }
            }
            slices.retain(|_, range| range.is_some_and(|(least, most)| least < most));
            slices.keys().nth(slices.len() / 2).copied()
        };
        Some(UVec3::new(across(0)?, across(1)?, across(2)?))
    }

    /// The codes at the outer faces of a level with so many samples along x, y and z. NaN stands for a
    /// sample without a value.
    pub(crate) fn outside(&self, size: UVec3) -> Vec<f64> {
        let last = size.saturating_sub(UVec3::ONE);
        let mut codes = Vec::new();
        for part in &self.parts {
            let (first, size) = part.extent();
            let is_outside = |i: usize| {
                let at = first + position(i * self.step, size);
                // Along an axis with one sample everything would be outside.
                ((at.cmpeq(UVec3::ZERO) | at.cmpeq(last)) & last.cmpgt(UVec3::ZERO)).any()
            };
            let there = part.codes.iter().enumerate().filter(|&(i, _)| is_outside(i));
            codes.extend(there.map(|(_, code)| code));
        }
        codes
    }
}

impl Part {
    const fn time(&self) -> u32 {
        self.region.0[0].start
    }

    /// Its first sample along x, y and z, and how many there are.
    fn extent(&self) -> (UVec3, UVec3) {
        let [_, _, z, y, x] = &self.region.0;
        let first = UVec3::new(x.start, y.start, z.start);
        (first, UVec3::new(x.end, y.end, z.end) - first)
    }

    /// Adds places of up to so many samples, of which every n-th was taken.
    fn divide(&self, samples: u64, step: usize, without: &[f64], places: &mut Vec<Place>) {
        let [time, channel, ..] = &self.region.0;
        let (first, size) = self.extent();
        let mut edge = size.max(UVec3::ONE);
        while num::volume(edge) > samples {
            let longest = edge.max_position();
            edge[longest] = edge[longest].div_ceil(2);
        }
        // What is left over at the far ends belongs to the last places there.
        let count = (size / edge).max(UVec3::ONE);
        let mut boxes = vec![Vec::new(); index(count - 1, count) + 1];
        let counts = |code: &f64| !code.is_nan() && !without.contains(code);
        for (i, &code) in self.codes.iter().enumerate().filter(|(_, code)| counts(code)) {
            let place = (position(i * step, size) / edge).min(count - 1);
            if let Some(samples) = boxes.get_mut(index(place, count)) {
                samples.push((code, i * step));
            }
        }
        let before = places.len();
        for (i, mut samples) in boxes.into_iter().enumerate() {
            samples.sort_unstable_by(|(a, _), (b, _)| a.total_cmp(b));
            let code = |sample: Option<&(f64, usize)>| sample.map_or(f64::NAN, |(code, _)| *code);
            let sample = |&(code, i): &(f64, usize)| {
                let at = first + position(i, size);
                Sample { code, at: [time.start, channel.start, at.z, at.y, at.x] }
            };
            let outliers = (samples.len() / 100).max(1);
            let rest = outliers..samples.len().saturating_sub(outliers).max(outliers);
            let rest = samples.get(rest).unwrap_or_default();
            let place = position(i, count);
            let [low, high] = [place.saturating_sub(UVec3::ONE), (place + 1).min(count - 1)];
            let mut near = Vec::new();
            for z in low.z..=high.z {
                for y in low.y..=high.y {
                    near.extend(
                        (low.x..=high.x).map(|x| before + index(UVec3::new(x, y, z), count)),
                    );
                }
            }
            let from = first + place * edge;
            places.push(Place {
                time: time.start,
                from,
                to: UVec3::select((place + 1).cmpeq(count), first + size, from + edge),
                range: (code(samples.first()), code(samples.last())),
                dark: rest.first().map(sample),
                bright: rest.last().map(sample),
                near,
            });
        }
    }
}

/// The smallest range that holds both.
pub(crate) fn hull(a: Option<(f64, f64)>, b: Option<(f64, f64)>) -> Option<(f64, f64)> {
    match (a, b) {
        (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.max(b.1))),
        (a, b) => a.or(b),
    }
}

/// Where something is in a box of so many, if they are counted along x first and z last.
fn position(index: usize, size: UVec3) -> UVec3 {
    let (nx, ny) = (size.x as usize, size.y as usize);
    let at = [index % nx, index / nx % ny, index / (nx * ny)];
    at.map(|i| u32::try_from(i).unwrap_or(u32::MAX)).into()
}

/// The other way round.
const fn index(at: UVec3, size: UVec3) -> usize {
    (at.z as usize * size.y as usize + at.y as usize) * size.x as usize + at.x as usize
}
