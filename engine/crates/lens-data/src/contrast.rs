//! A display window for a channel whose file does not state one.
//!
//! It is one window for the whole channel, whatever slice, time point or zoom is shown, and
//! the same data always give the same one.
//!
//! How many samples are bright does not say whether they matter: a hundred cells may have as
//! many as one speck of dust. It matters in how many places something is. So whatever was
//! looked at is divided into about a thousand places, and the farther one of them is from
//! what is usual, the more others must be about as far, or it does not count. Only what fills a
//! good part of the picture always counts.
//!
//! The reader looks twice:
//!
//! 1. At a coarse level, at several time points, in chunks that are spread evenly.
//! 2. At full resolution, in the chunk that holds the end of the window. Coarse samples are
//!    mostly averages: thin bright structures are pale there, and with a window made from
//!    averages alone they would burn out.
//!
//! Nothing can be shown without a window, and on a slow line all of this takes a second or
//! more. So there is also a glance: the same at three places. Mostly it says nearly the same,
//! but it may miss what is rare.

use std::collections::BTreeSet;

use lens_core::{Semantics, SourceInfo, Window, glam::UVec3, num};
use serde::{Deserialize, Serialize};

use crate::{
    grid::{ChunkId, Grid, Region},
    look::{Look, Place, Sample, several},
};

/// How to show a channel, judged by its samples. In physical units.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Contrast {
    /// Shows what was seen, apart from a few outliers.
    pub window: Window,
    /// The smallest and the largest value that was seen, outliers included. The channel may
    /// hold values beyond it.
    pub range: Window,
    /// Whether there is nothing else to look at. Otherwise this is what a glance has shown.
    pub is_final: bool,
}

/// How much of a channel to look at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extent {
    /// Three places, for the first picture.
    Glance,
    /// As much as it takes.
    Full,
}

/// Plain data to look at in the overview, in bytes. More if those are few chunks.
const OVERVIEW: u64 = 16 << 20;
/// No more chunks than this, however small they are. Each of them may be a fetch.
const CHUNKS: u64 = 24;
/// Chunks for a glance.
const FEW: u64 = 3;
/// A level with fewer samples at one time point is too coarse for the overview.
const ENOUGH: u64 = 1 << 16;
/// A larger chunk of level 0 is not read.
const LARGEST_FINE: u64 = 16 << 20;
/// The same for a glance.
const LARGEST_AT_A_GLANCE: u64 = 2 << 20;
/// Samples to compare in each of the two looks.
const SAMPLES: u64 = 1 << 19;
/// Noise is not farther from the middle than this many times its width in a quiet place.
const NOISE: f64 = 1.5;
/// Things may be this many times as far from the middle as is usual, however rare they are.
const USUAL: f64 = 2.5;
/// For each further time, this share of all places must be about as far.
const SHARE: f64 = 0.02;
/// Those are about as far that are at least this much of the way. The brightest place of a long
/// vessel is alone at the top, but the others are nearly as bright.
const ABOUT: f64 = 0.8;
/// At most one sample in so many lies beyond an end of the window. What more of them have is
/// not rare, however far it is from what is usual: a cell may fill half of a picture.
const BEYOND: usize = 20;
/// Fewer places than one in so many do not say what is usual.
const TOO_FEW: usize = 32;

/// Finds a window for one channel.
#[derive(Debug)]
pub(crate) struct Survey {
    channel: u32,
    extent: Extent,
    is_final: bool,
    look: Look,
    /// What the first look has found, once it is over.
    overview: Option<Seen>,
}

/// The first look at a channel, and the chunks it needs. `None` if they are too large to be
/// read only for this. The interface draws its histogram from the samples of a full one.
pub(crate) fn overview(
    grids: &[Grid],
    channel: u32,
    extent: Extent,
) -> Option<(BTreeSet<ChunkId>, Look)> {
    let is_enough = |grid: &&Grid| grid.all(0, channel).samples() >= ENOUGH;
    let grid = grids.iter().rfind(is_enough).or(grids.first())?;
    let most = match extent {
        Extent::Glance => FEW,
        Extent::Full => CHUNKS,
    };
    let chunks = several(grid, OVERVIEW / grid.chunk_bytes.max(1), most);
    let at_once: u128 = grid.chunks_at_once().iter().product();
    let at_once = u64::try_from(at_once).unwrap_or(u64::MAX).max(1);
    let whole = chunks / at_once;
    let ([times, ..], [together, ..]) = (grid.size, grid.chunk);
    // What is there only for a moment is found the sooner, the more time points are looked at.
    // There are three, or as many as can be seen as a whole. If all chunks are needed anyway,
    // more time points cost nothing.
    let is_all = whole >= times.div_ceil(together.max(1)).into();
    let looks = if is_all { CHUNKS } else { whole.max(3).min(chunks) }.min(times.into());
    let count = if is_all { looks * at_once } else { chunks };
    let last = u64::from(times.saturating_sub(1));
    let moment = |i: u64| u32::try_from(i * last / (looks - 1).max(1)).unwrap_or(0);
    let moments: Vec<u32> = (0..looks).map(moment).collect();
    if moments.is_empty() {
        return None;
    }
    let places = grid.spread(channel, &moments, count);
    Some(Look::new(grid, channel, places, SAMPLES))
}

/// Where the second look goes after this first one, if there is one.
fn closer<'a>(grids: &'a [Grid], overview: &Look, extent: Extent) -> Option<&'a Grid> {
    let most = match extent {
        Extent::Glance => LARGEST_AT_A_GLANCE,
        Extent::Full => LARGEST_FINE,
    };
    grids.first().filter(|fine| overview.level() > 0 && fine.chunk_bytes <= most)
}

impl Survey {
    /// Says which chunks are needed for the first look. `None` if they are too large.
    pub(crate) fn new(
        grids: &[Grid],
        channel: u32,
        extent: Extent,
    ) -> Option<(BTreeSet<ChunkId>, Self)> {
        let (needed, look) = overview(grids, channel, extent)?;
        // With as many chunks, a glance looks at the same samples.
        let is_full = needed.len() == overview(grids, channel, Extent::Full)?.0.len();
        let goes_closer = |extent| closer(grids, &look, extent).is_some();
        let is_final = is_full && goes_closer(extent) == goes_closer(Extent::Full);
        Some((needed, Self { channel, extent, is_final, look, overview: None }))
    }

    pub(crate) fn look(&mut self) -> &mut Look {
        &mut self.look
    }

    /// Goes on to the second look, and says which chunks it needs. `None` if there is
    /// nothing left to look at.
    pub(crate) fn go_on(&mut self, info: &SourceInfo, grids: &[Grid]) -> Option<BTreeSet<ChunkId>> {
        if self.overview.is_some() {
            return None;
        }
        let look = std::mem::take(&mut self.look);
        let overview = self.overview.insert(Seen::new(&look, None));
        let fine = closer(grids, &look, self.extent)?;
        let places = match overview.farthest() {
            Some(sample) => vec![chunk_below(info, fine, look.level(), sample.at)?],
            // Fine samples may differ where the coarse ones are all the same.
            None => fine.spread(self.channel, &[0], 2),
        };
        let (needed, look) = Look::new(fine, self.channel, places, SAMPLES);
        self.look = look;
        Some(needed)
    }

    /// `None` if there is no difference to show. Of a colour that is one where it is black
    /// everywhere.
    pub(crate) fn finish(self, info: &SourceInfo) -> Option<Contrast> {
        let mut overview = self.overview.unwrap_or_default();
        let closer = Seen::new(&self.look, overview.others);
        let middle = overview.middle.or(closer.middle)?;
        let range = hull(overview.range, closer.range)?;
        let (mut low, mut high) = overview.common.unwrap_or((middle, middle));
        // An average does not say that some of its samples were no measurements.
        for code in &closer.unmeasured {
            let is_dark = *code < middle;
            if !overview.unmeasured.contains(code) {
                *(if is_dark { &mut low } else { &mut high }) = middle;
            }
            for place in &mut overview.places {
                let end = if is_dark { &mut place.dark } else { &mut place.bright };
                *end = None;
            }
        }
        let ends = ends(&[&overview, &closer], middle).into_iter().map(|end| end.code);
        let window = (low.min(middle), high.max(middle));
        let window = ends.fold(window, |(low, high), end| (low.min(end), high.max(end)));
        let window = if window.0 < window.1 { window } else { range };
        let scale = info.channels.get(self.channel as usize)?.scale;
        let physical = |(low, high)| Some(Window::new(scale.physical(low)?, scale.physical(high)?));
        let mut window = physical(window)?;
        if info.semantics == Semantics::Rgb {
            // Black is where there is no light, not where a picture is darkest.
            window.low = window.low.min(0.0);
        }
        let range = physical(range)?;
        let contrast = Contrast { window, range, is_final: self.is_final };
        (window.low < window.high).then_some(contrast)
    }
}

/// The chunk of level 0 that holds the middle of a sample of another level, and the time
/// point.
fn chunk_below(
    info: &SourceInfo,
    fine: &Grid,
    level: usize,
    [time, channel, z, y, x]: [u32; 5],
) -> Option<(ChunkId, u32)> {
    let middle = info.levels.get(level)?.geometry.to_base(UVec3::new(x, y, z).as_dvec3());
    let index = num::to_uvec3(num::nearest_samples(middle)).min(info.size() - UVec3::ONE);
    let at = [time, channel, index.z, index.y, index.x];
    let chunk = *fine.chunks(&Region(at.map(|i| i..i + 1))).first()?;
    Some((chunk, time))
}

/// What a look has found, in codes.
#[derive(Debug, Default)]
struct Seen {
    /// The smallest and the largest code.
    range: Option<(f64, f64)>,
    /// What the ends of the window are measured from.
    middle: Option<f64>,
    /// The codes that all but one in [`BEYOND`] are above, and below.
    common: Option<(f64, f64)>,
    /// How far from the middle a place is at most if it holds nothing but noise.
    noise: f64,
    /// Codes that stand for no measurement.
    unmeasured: Vec<f64>,
    /// The same as `common`, but without any code that so many samples share that it might be
    /// one of those.
    others: Option<(f64, f64)>,
    places: Vec<Place>,
}

impl Seen {
    /// The second look is at one place only, so it takes the `others` of the first.
    fn new(look: &Look, others: Option<(f64, f64)>) -> Self {
        let mut codes: Vec<f64> = look.codes().flatten().copied().collect();
        codes.retain(|code| !code.is_nan());
        let range = codes.iter().fold(None, |range, &code| hull(range, Some((code, code))));
        let mut places = look.places();
        let shared = shared(range, &codes);
        let mut rest: Vec<f64> = codes.iter().copied().filter(|c| !shared.contains(c)).collect();
        let others = others.or_else(|| common(&mut rest));
        let unmeasured = unmeasured(shared, others, &codes, &places);
        for place in places.iter_mut().filter(|place| holds(place, &unmeasured)) {
            (place.dark, place.bright) = (None, None);
        }
        codes.retain(|code| !unmeasured.contains(code));
        let common = common(&mut codes);
        Self {
            range,
            middle: usual(codes),
            common,
            noise: noise(&places),
            unmeasured,
            others,
            places,
        }
    }

    /// Where the window would end with this look alone, on the side where it is wider.
    fn farthest(&self) -> Option<Sample> {
        let middle = self.middle?;
        let distance = |end: &Sample| (end.code - middle).abs();
        let ends = ends(&[self], middle).into_iter().filter(|end| distance(end) > 0.0);
        ends.max_by(|a, b| distance(a).total_cmp(&distance(b)))
    }

    /// How far each place is from the middle on one side. NaN if it does not count.
    fn distances(&self, side: Side, middle: f64) -> Vec<f64> {
        let distance = |place| side.end(place).map_or(f64::NAN, |end| side.distance(middle, end));
        self.places.iter().map(distance).collect()
    }

    /// The end of the window on one side: the farthest place that is not too rare. Things are
    /// `usually` so far from the middle.
    fn end(&self, side: Side, middle: f64, noise: f64, usually: f64) -> Option<Sample> {
        let distances = self.distances(side, middle);
        let is_rare = |i: usize, place: &Place| {
            let Some(&far) = distances.get(i).filter(|&&far| far > noise) else { return false };
            // At one time point everything may be brighter than at all others.
            let there = self.places.iter().zip(&distances).filter(|(p, _)| p.time == place.time);
            let (mut all, mut about) = (0, 0);
            for (_, &distance) in there.filter(|(_, distance)| !distance.is_nan()) {
                all += 1;
                about += u64::from(distance >= ABOUT * far);
            }
            num::count(about) < SHARE * (far / usually - USUAL) * num::count(all)
        };
        // What touches a rare place is only its blurred edge.
        let is_beside = around(&self.places, is_rare);
        let others = self.places.iter().zip(&distances).zip(is_beside);
        let counts = others.filter(|((_, far), is_beside)| !is_beside && !far.is_nan());
        let farthest = counts.max_by(|((_, a), _), ((_, b), _)| a.total_cmp(b));
        farthest.and_then(|((place, _), _)| side.end(place))
    }
}

/// The dark or the bright side of the middle.
#[derive(Clone, Copy)]
enum Side {
    Dark,
    Bright,
}

impl Side {
    const fn end(self, place: &Place) -> Option<Sample> {
        match self {
            Self::Dark => place.dark,
            Self::Bright => place.bright,
        }
    }

    fn distance(self, middle: f64, end: Sample) -> f64 {
        match self {
            Self::Dark => middle - end.code,
            Self::Bright => end.code - middle,
        }
    }
}

/// The ends of a window that shows what was found in all of these looks.
fn ends(looks: &[&Seen], middle: f64) -> Vec<Sample> {
    // Averages have less noise. The last look is the one at full resolution.
    let noise = looks.iter().rev().map(|seen| seen.noise).find(|&noise| noise > 0.0);
    let noise = noise.unwrap_or(0.0);
    let sides = || looks.iter().flat_map(|seen| [(seen, Side::Dark), (seen, Side::Bright)]);
    // A large thing fills many places. It counts once, where it is farthest from the middle.
    let mut things = Vec::new();
    for (seen, side) in sides() {
        let distances = seen.distances(side, middle);
        for (i, (place, &far)) in seen.places.iter().zip(&distances).enumerate() {
            let is_farther = |&other: &usize| {
                distances.get(other).is_some_and(|&at| at > far || (at >= far && other < i))
            };
            if far > noise && !place.near.iter().any(is_farther) {
                things.push(far);
            }
        }
    }
    let half = things.len().saturating_sub(1) / 2;
    let usually = nth(&mut things, half).unwrap_or(1.0);
    sides().filter_map(|(seen, side)| seen.end(side, middle, noise, usually)).collect()
}

/// How many samples have a code that is no farther from this one.
fn within(codes: &[f64], code: f64, distance: f64) -> usize {
    codes.iter().filter(|&&other| (other - code).abs() <= distance).count()
}

/// The smallest and the largest code, if at least a thousandth of the samples have it.
fn shared(range: Option<(f64, f64)>, codes: &[f64]) -> Vec<f64> {
    let mut ends = range.map_or(Vec::new(), |(least, most)| vec![least, most]);
    ends.retain(|&code| 1000 * within(codes, code, 0.0) >= codes.len());
    ends
}

/// Which of the shared codes are no measurements: a margin that was filled with one number, or
/// what was too bright for the camera. More samples have such a code than one near it, and it
/// is far from the window of all others.
///
/// The background of a mask is no margin. There the places that do not touch it show little: most
/// are inside of a cell, and have one number. So the codes of the others count as well.
fn unmeasured(
    mut shared: Vec<f64>,
    others: Option<(f64, f64)>,
    codes: &[f64],
    places: &[Place],
) -> Vec<f64> {
    // What touches such a place is made from both, or it is stray light.
    let is_beside = around(places, |_, place| holds(place, &shared));
    let rest = places.iter().zip(is_beside).filter(|(_, is_beside)| !is_beside);
    let (mut low, mut high): (Vec<f64>, Vec<f64>) =
        rest.filter_map(|(place, _)| difference(place)).unzip();
    if TOO_FEW * low.len() < places.len() {
        shared.retain(|&code| BEYOND * within(codes, code, 0.0) < codes.len());
    }
    let rare = low.len() / 64;
    let last = low.len().saturating_sub(1);
    let window = nth(&mut low, rare).zip(nth(&mut high, last - rare));
    let Some((low, high)) = window.and_then(|window| hull(Some(window), others)) else {
        return Vec::new();
    };
    shared.retain(|&code| {
        let distance = (low - code).max(code - high);
        let near = within(codes, code, distance / 2.0);
        distance > 2.0 * (high - low) && near <= 2 * within(codes, code, 0.0)
    });
    shared
}

/// How far from the middle a place is at most if it holds nothing but noise.
fn noise(places: &[Place]) -> f64 {
    let differences = places.iter().filter_map(difference);
    let mut widths: Vec<f64> = differences.map(|(low, high)| high - low).collect();
    let quiet = widths.len() / 10;
    NOISE * nth(&mut widths, quiet).unwrap_or(0.0)
}

/// The code that has as many others below it as above. If more than half are one and the same,
/// that is a mask or an empty background, and the others decide.
fn usual(mut codes: Vec<f64>) -> Option<f64> {
    let half = codes.len() / 2;
    let middle = nth(&mut codes, half)?;
    #[expect(clippy::float_cmp, reason = "one and the same code")]
    codes.retain(|&code| code != middle);
    let rest = codes.len();
    if rest < half { nth(&mut codes, rest / 2).or(Some(middle)) } else { Some(middle) }
}

/// The codes that all but one in [`BEYOND`] are above, and below.
fn common(codes: &mut [f64]) -> Option<(f64, f64)> {
    let few = codes.len() / BEYOND;
    let last = codes.len().checked_sub(1)?;
    Some((nth(codes, few)?, nth(codes, last - few)?))
}

/// The darkest and the brightest code of a place, if it counts and they differ.
fn difference(place: &Place) -> Option<(f64, f64)> {
    Some((place.dark?.code, place.bright?.code)).filter(|(low, high)| low < high)
}

/// Whether one of these codes is the smallest or the largest of a place.
fn holds(place: &Place, codes: &[f64]) -> bool {
    codes.contains(&place.range.0) || codes.contains(&place.range.1)
}

/// For each place whether something is so there, or in one that touches it.
fn around(places: &[Place], is_so: impl Fn(usize, &Place) -> bool) -> Vec<bool> {
    let is_so: Vec<bool> = places.iter().enumerate().map(|(i, place)| is_so(i, place)).collect();
    let is_so = |&i: &usize| is_so.get(i).copied().unwrap_or(false);
    places.iter().map(|place| place.near.iter().any(is_so)).collect()
}

/// The value that has `n` smaller ones.
fn nth(values: &mut [f64], n: usize) -> Option<f64> {
    (n < values.len()).then(|| *values.select_nth_unstable_by(n, f64::total_cmp).1)
}

/// The smallest range that holds both.
fn hull(a: Option<(f64, f64)>, b: Option<(f64, f64)>) -> Option<(f64, f64)> {
    match (a, b) {
        (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.max(b.1))),
        (a, b) => a.or(b),
    }
}
