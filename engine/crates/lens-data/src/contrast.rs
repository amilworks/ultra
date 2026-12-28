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
//! Whether the samples of a file are labels can only be seen at full resolution, too. Where a few
//! small cells lie in a large field, one chunk may hold one of them, and nobody can tell. Then the
//! reader goes on to a few more.
//!
//! Nothing can be shown without a window, and on a slow line all of this takes a second or
//! more. So there is also a glance: the same at three places. Mostly it says nearly the same,
//! but it may miss what is rare. A slice may be there before the server has computed the coarse
//! level, which can take many seconds. Then a glance is at three places of that slice.

use std::collections::{BTreeMap, BTreeSet};

use lens_core::{LevelGeometry, Semantics, SourceInfo, Window, glam::UVec3, num};
use serde::{Deserialize, Serialize};

use crate::{
    chunk::Samples,
    grid::{ChunkId, Grid, Region},
    labels::Neighbours,
    look::{Look, Place, Sample, hull, reach, several},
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
    /// The slices across x, y and z in the middle of all in which samples differ, at the time point
    /// that a file shows first, or at the nearest one that was looked at. `None` if there are none,
    /// and at a glance that is not final, unless it has found labels. Nobody looks at those again.
    pub middle: Option<UVec3>,
    /// The median of the samples at the outer faces of the data. `None` if most of them have no
    /// value, if none was looked at, and at a glance that is not final.
    pub outside: Option<f64>,
    /// Whether the samples look like labels, the numbers of objects. Only those of a file with one
    /// channel can. `None` if a glance that is not final has shown too little to tell, and for
    /// what is in sight.
    pub looks_like_labels: Option<bool>,
}

/// How much of a channel to look at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extent {
    /// Three places, for the first picture.
    Glance,
    /// Three places of what is on screen, in the level it is drawn from and no other.
    GlanceAt(InSight),
    /// As much as it takes.
    Full,
    /// Only what is on screen.
    Sight(InSight),
}

/// What is on screen: samples of level 0 at one time point, and the level they are drawn from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InSight {
    /// The time point.
    pub time: u32,
    /// The level.
    pub level: u32,
    /// The first sample along x, y and z, and the one behind the last.
    pub ends: [UVec3; 2],
}

impl Extent {
    /// The finest grid to look at. Level 0 may be there in several kinds of chunks. What is on
    /// screen may be in few of one kind and in all of another.
    fn finest<'a>(self, info: &SourceInfo, grids: &'a [Grid], channel: u32) -> Option<&'a Grid> {
        let (Self::GlanceAt(sight) | Self::Sight(sight)) = self else { return grids.first() };
        let bytes = |grid: &&Grid| {
            let chunks = grid.chunks_at_once(&self.region(info, grid, channel));
            chunks.saturating_mul(grid.chunk_bytes.into())
        };
        grids.iter().filter(|grid| grid.level == sight.level).min_by_key(bytes)
    }

    /// The samples to choose from in a level. They are the same at every time point.
    fn region(self, info: &SourceInfo, grid: &Grid, channel: u32) -> Region {
        match self {
            Self::Glance | Self::Full => grid.all(0, channel),
            Self::GlanceAt(sight) | Self::Sight(sight) => {
                let InSight { time, ends, .. } = sight;
                let geometry = info.levels.get(grid.level as usize).map(|level| level.geometry);
                let geometry = geometry.unwrap_or(LevelGeometry::base(UVec3::ZERO));
                grid.within(time, channel, &geometry, ends)
            }
        }
    }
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
/// So many more chunks are read if what was seen may be labels but does not suffice to tell: first
/// one, because that is enough for a picture, and then the others. None is larger than at a glance.
const FURTHER: [usize; 2] = [1, 5];
/// Samples to compare in each of the two looks.
const SAMPLES: u64 = 1 << 19;
/// Noise is not farther from the middle than this many times its width in a quiet place.
const NOISE: f64 = 1.5;
/// Things may be this many times as far from the middle as they usually are, however rare they are.
/// A window for more would show the usual ones too dark.
const USUAL: f64 = 2.0;
/// They may also be this many times as far as the areas, like the bones in a head.
const BESIDE: f64 = 2.5;
/// Beyond both, this share of all places must be about as far, for each time the usual distance
/// that is added.
const SHARE: f64 = 0.02;
/// Those are about as far that are at least this much of the way. The brightest place of a long
/// vessel is alone at the top, but the others are nearly as bright.
const ABOUT: f64 = 0.8;
/// At most one sample in so many lies beyond an end of the window. What more of them have is
/// not rare, however far it is from what is usual: a cell may fill half of a picture.
const BEYOND: usize = 20;
/// Glass, tissue or all nuclei together are large areas. They end where one sample in [`BEYOND`]
/// lies beyond. Only things that are more than this many times as far say what is usual.
const APART: f64 = 2.0;
/// For each of these things, they may be this many times as far as the areas.
const EACH: f64 = 2.0;
/// So many of them in one slice at one time point are always enough.
const MANY: usize = 25;
/// What is in more separate spots than one for so many places may be everywhere.
const SPREAD: usize = 50;
/// Fewer places than one in so many do not say what is usual.
const TOO_FEW: usize = 32;
/// One spot touches no more places than this: its own, and the 26 around it.
const TOUCHED: usize = 27;

/// Finds a window for one channel.
#[derive(Debug)]
pub(crate) struct Survey {
    channel: u32,
    extent: Extent,
    is_final: bool,
    look: Look,
    /// The level of the first look.
    level: usize,
    /// What it has found, once it is over.
    overview: Option<Seen>,
    /// [`Contrast::middle`], and [`Contrast::outside`] as a code.
    middle: Option<UVec3>,
    outside: Option<f64>,
    /// What the samples of level 0 say about [`Contrast::looks_like_labels`]. `None` if they
    /// cannot be labels.
    neighbours: Option<Neighbours>,
    /// The chunks that they are from.
    compared: BTreeSet<ChunkId>,
    /// How many times it has gone on because they did not suffice.
    steps: usize,
}

/// The first look at a channel, and the chunks it needs. `None` if they are too large to be
/// read only for this. The interface draws its histogram from the samples of a full one.
///
/// While the server unpacks a file, only so many time points are `there`. A glance is content with
/// them, because somebody waits for it. A full look waits for the rest.
pub(crate) fn overview(
    info: &SourceInfo,
    grids: &[Grid],
    channel: u32,
    extent: Extent,
    there: u32,
) -> Option<(BTreeSet<ChunkId>, Look)> {
    if matches!(extent, Extent::GlanceAt(at) | Extent::Sight(at) if at.time >= info.times) {
        return None;
    }
    let finest = extent.finest(info, grids, channel)?;
    // A coarse sample may reach beyond the data, and over a box that holds none.
    if extent.region(info, finest, channel).is_empty() {
        return None;
    }
    let is_enough = |grid: &&Grid| extent.region(info, grid, channel).samples() >= ENOUGH;
    // The server may have yet to compute a coarser one than that on screen.
    let may_be_coarser = !matches!(extent, Extent::GlanceAt(_));
    let mut coarser = grids.iter().filter(|grid| may_be_coarser && grid.level > finest.level);
    let grid = coarser.rfind(is_enough).unwrap_or(finest);
    let region = extent.region(info, grid, channel);
    let most = match extent {
        Extent::Glance | Extent::GlanceAt(_) => FEW,
        Extent::Full | Extent::Sight(_) => CHUNKS,
    };
    let chunks = several(grid, OVERVIEW / grid.chunk_bytes.max(1), most);
    let at_once = u64::try_from(grid.chunks_at_once(&region)).unwrap_or(u64::MAX).max(1);
    let whole = chunks / at_once;
    let ([times, ..], [together, ..]) = (grid.size, grid.chunk);
    let times = match extent {
        Extent::Glance => times.min(there),
        Extent::GlanceAt(_) | Extent::Full | Extent::Sight(_) => times,
    };
    // What is there only for a moment is found the sooner, the more time points are looked at.
    // There are three, or as many as can be seen as a whole. If all chunks are needed anyway,
    // more time points cost nothing.
    let is_all = whole >= times.div_ceil(together.max(1)).into();
    // Those of a video cost most: a decoder has to go to each of them.
    let looks = match (info.is_film, is_all) {
        (true, _) => FEW.min(chunks),
        (false, true) => CHUNKS,
        (false, false) => whole.max(3).min(chunks),
    };
    let looks = looks.min(times.into());
    let count = if is_all { looks * at_once } else { chunks };
    let last = u64::from(times.saturating_sub(1));
    let moment = |i: u64| u32::try_from(i * last / (looks - 1).max(1)).unwrap_or(0);
    let moments: Vec<u32> = match extent {
        Extent::Glance | Extent::Full => (0..looks).map(moment).collect(),
        Extent::GlanceAt(sight) | Extent::Sight(sight) => vec![sight.time],
    };
    if moments.is_empty() {
        return None;
    }
    let places = grid.spread(&region, &moments, count);
    Some(Look::new(grid, &region, places, SAMPLES))
}

/// Where the second look goes after this first one, if there is one.
fn closer<'a>(
    info: &SourceInfo,
    grids: &'a [Grid],
    channel: u32,
    overview: &Look,
    extent: Extent,
) -> Option<&'a Grid> {
    let most = match extent {
        Extent::Glance | Extent::GlanceAt(_) => LARGEST_AT_A_GLANCE,
        Extent::Full | Extent::Sight(_) => LARGEST_FINE,
    };
    let fine = extent.finest(info, grids, channel)?;
    (overview.level() > fine.level as usize && fine.chunk_bytes <= most).then_some(fine)
}

impl Survey {
    /// Says which chunks are needed for the first look. `None` if they are too large.
    pub(crate) fn new(
        info: &SourceInfo,
        grids: &[Grid],
        channel: u32,
        extent: Extent,
        there: u32,
    ) -> Option<(BTreeSet<ChunkId>, Self)> {
        let (needed, look) = overview(info, grids, channel, extent, there)?;
        let is_final = match extent {
            Extent::Glance => {
                // With the same chunks, a glance looks at the same samples.
                let is_full = needed == overview(info, grids, channel, Extent::Full, there)?.0;
                let goes_closer = |extent| closer(info, grids, channel, &look, extent).is_some();
                is_full && goes_closer(extent) == goes_closer(Extent::Full)
            }
            Extent::GlanceAt(_) => false,
            Extent::Full | Extent::Sight(_) => true,
        };
        let can_be_labels = info.semantics == Semantics::Intensity
            && info.channels.len() == 1
            && !matches!(extent, Extent::Sight(_));
        let survey = Self {
            channel,
            extent,
            is_final,
            level: look.level(),
            look,
            overview: None,
            middle: None,
            outside: None,
            neighbours: can_be_labels.then(Neighbours::default),
            compared: BTreeSet::new(),
            steps: 0,
        };
        Some((needed, survey))
    }

    pub(crate) fn add(&mut self, chunk: &Samples<'_>) {
        self.look.add(chunk);
        // The first array is level 0.
        if let (Some(neighbours), 0) = (&mut self.neighbours, chunk.chunk.array) {
            neighbours.add(chunk);
            self.compared.insert(chunk.chunk);
        }
    }

    /// Goes on to the second look and beyond it, and says which chunks it needs. `None` if there
    /// is nothing left to look at.
    pub(crate) fn go_on(&mut self, info: &SourceInfo, grids: &[Grid]) -> Option<BTreeSet<ChunkId>> {
        if self.overview.is_some() {
            return self.go_further(info, grids);
        }
        let look = std::mem::take(&mut self.look);
        // The first picture waits for a glance, and does not need these.
        if self.is_final {
            let geometry = info.levels.get(self.level)?.geometry;
            self.middle = middle_slices(info, &look);
            let mut outside = look.outside(geometry.size);
            let all = outside.len();
            outside.retain(|code| !code.is_nan());
            // If most have no value, the others do not say what is there.
            let is_known = 2 * outside.len() >= all;
            let half = outside.len() / 2;
            self.outside = nth(&mut outside, half).filter(|_| is_known);
        } else if self.level == 0 && self.has_labels() {
            self.middle = middle_slices(info, &look);
        }
        let overview = self.overview.insert(Seen::new(&look, None));
        let fine = closer(info, grids, self.channel, &look, self.extent)?;
        let region = self.extent.region(info, fine, self.channel);
        let places = match overview.farthest() {
            Some(sample) => vec![chunk_below(info, fine, &region, look.level(), sample.at)?],
            // Fine samples may differ where the coarse ones are all the same.
            None => fine.spread(&region, &[region.0[0].start], 2),
        };
        let (needed, look) = Look::new(fine, &region, places, SAMPLES);
        self.look = look;
        Some(needed)
    }

    /// Whether what it has seen so far looks like labels.
    fn has_labels(&self) -> bool {
        self.neighbours.as_ref().and_then(Neighbours::are_labels) == Some(true)
    }

    /// Goes on to the chunks of level 0 with the most places in which something begins or ends, if
    /// it is not known yet whether there are labels. The window stays the same, and somebody waits
    /// for that of a glance. So a glance only says that there is more to look at.
    fn go_further(&mut self, info: &SourceInfo, grids: &[Grid]) -> Option<BTreeSet<ChunkId>> {
        if self.neighbours.as_ref()?.are_labels().is_some() {
            return None;
        }
        let most = *FURTHER.get(self.steps)?;
        self.steps += 1;
        let fine = grids.first().filter(|fine| fine.chunk_bytes <= LARGEST_AT_A_GLANCE)?;
        let region = self.extent.region(info, fine, self.channel);
        let places = self.overview.iter().flat_map(|overview| &overview.places);
        let differ = places.filter(|place| place.range.0 < place.range.1);
        let below = differ.filter_map(|place| {
            // A place may be many slices deep, and a chunk only a few. What differs in the place
            // may lie beside the one in its middle.
            let differs = |end: &Sample| place.dark.is_some_and(|dark| dark.code < end.code);
            let middle = (place.from + place.to) / 2;
            let middle = [place.time, self.channel, middle.z, middle.y, middle.x];
            let at = place.bright.filter(differs).map_or(middle, |end| end.at);
            Some(chunk_below(info, fine, &region, self.level, at)?.0)
        });
        let mut below: Vec<ChunkId> = below.filter(|it| !self.compared.contains(it)).collect();
        let mut chunks = BTreeSet::new();
        while chunks.len() < most {
            let places = |chunk: &&ChunkId| below.iter().filter(|other| other == chunk).count();
            let Some(&fullest) = below.iter().max_by_key(places) else { break };
            below.retain(|&chunk| chunk != fullest);
            chunks.insert(fullest);
        }
        if self.extent != Extent::Glance {
            return Some(chunks);
        }
        if !chunks.is_empty() {
            (self.is_final, self.middle, self.outside) = (false, None, None);
        }
        None
    }

    /// `None` if there is no difference to show. Of a colour that is one where it is black
    /// everywhere.
    pub(crate) fn finish(self, info: &SourceInfo) -> Option<Contrast> {
        let mut overview = self.overview.unwrap_or_default();
        let mut closer = Seen::new(&self.look, overview.others);
        let range = hull(overview.range, closer.range)?;
        // An average does not say that some of its samples were no measurements. If they are
        // everywhere, no average is right. In a small cell, one of them touches every place.
        let is_new = |code: &f64| !overview.scattered.contains(code);
        if closer.filled() > TOUCHED && closer.scattered.iter().any(is_new) {
            overview = std::mem::take(&mut closer);
        }
        let middle = overview.middle.or(closer.middle)?;
        let (mut low, mut high) = overview.common.unwrap_or((middle, middle));
        // Where the window would end without the closer look.
        let ends_before = ends(&[&overview], middle);
        let geometry = |level: usize| Some(&info.levels.get(level)?.geometry);
        let (coarse, fine) = (geometry(self.level)?, geometry(self.look.level())?);
        for &code in &closer.unmeasured {
            // It may be the middle itself, which is that of the overview.
            let is_dark = closer.range.is_some_and(|(least, _)| code <= least);
            let (side, limit) =
                if is_dark { (Side::Dark, &mut low) } else { (Side::Bright, &mut high) };
            // An average does not say that some of its samples were no measurements. If the
            // overview has such samples everywhere, the ones beside them are averages of both.
            if closer.is_everywhere(code) || overview.scattered.contains(&code) {
                if !overview.unmeasured.contains(&code) {
                    *limit = middle;
                }
                overview.forget(side, |_, _| true);
                continue;
            }
            // But in this chunk it is known which ones have such samples in them.
            let such: Vec<_> = closer.places.iter().filter(|it| holds(it, &[code])).collect();
            let is_made = |end: &Sample| {
                let covers = reach(end.at, coarse, fine);
                such.iter().any(|place| place.is_under(end.at[0], covers))
            };
            // Asked once for each place, because there may be two thousand in both looks.
            let made = overview.places.iter().map(|place| side.end(place).filter(is_made));
            let made: Vec<Option<Sample>> = made.collect();
            let distance = |&end: &Sample| side.distance(middle, end);
            // How far the farthest of them is. NaN if there are none.
            let farthest = made.iter().flatten().map(distance).fold(f64::NAN, f64::max);
            // If it has made the end of the window, others may be like it.
            let far = ends_before.iter().map(distance).fold(0.0, f64::max);
            let is_like_it = |end: Sample| farthest >= far && distance(&end) >= ABOUT * farthest;
            overview.is_patchy = true;
            overview.forget(side, |at, place| {
                made.get(at).is_some_and(Option::is_some)
                    || holds(place, &[code])
                    || side.end(place).is_some_and(is_like_it)
            });
        }
        overview.common = Some((low, high));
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
        let outside = self.outside.and_then(|code| scale.physical(code));
        let is_final = self.is_final;
        let looks_like_labels = match (self.extent, self.neighbours) {
            (Extent::Sight(_), _) => None,
            (_, None) => Some(false),
            // Whoever has seen all there is to see does not leave it open.
            (_, Some(neighbours)) => neighbours.are_labels().or(is_final.then_some(false)),
        };
        // Nobody looks at labels again. So a glance that has found some also says where.
        let has_labels = looks_like_labels == Some(true);
        let seen = || has_labels.then(|| middle_slices(info, &self.look)).flatten();
        let middle = self.middle.or_else(seen);
        let contrast = Contrast { window, range, is_final, middle, outside, looks_like_labels };
        (window.low < window.high).then_some(contrast)
    }
}

/// [`Contrast::middle`], by what a look has seen. A coarse sample stands for the slice in its
/// middle.
fn middle_slices(info: &SourceInfo, look: &Look) -> Option<UVec3> {
    let geometry = info.levels.get(look.level())?.geometry;
    let at = look.middle(info.initial_time)?;
    let middle = num::to_uvec3(num::nearest_samples(geometry.to_base(at.as_dvec3())));
    Some(middle.min(info.size().saturating_sub(UVec3::ONE)))
}

/// The chunk of a finer level that holds the middle of a sample, and the time point.
fn chunk_below(
    info: &SourceInfo,
    fine: &Grid,
    region: &Region,
    level: usize,
    [time, channel, z, y, x]: [u32; 5],
) -> Option<(ChunkId, u32)> {
    let geometry = |level: usize| Some(&info.levels.get(level)?.geometry);
    let middle = geometry(level)?.to_base(UVec3::new(x, y, z).as_dvec3());
    let middle = geometry(fine.level as usize)?.from_base(middle);
    let index = num::to_uvec3(num::nearest_samples(middle));
    let mut at = [time, channel, index.z, index.y, index.x];
    for (at, range) in at.iter_mut().zip(&region.0).skip(2) {
        *at = (*at).clamp(range.start, range.end.checked_sub(1)?);
    }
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
    /// Codes that stand for no measurement, where they fill places.
    unmeasured: Vec<f64>,
    /// The same in single samples everywhere. What is beside them was measured.
    scattered: Vec<f64>,
    /// The same as `common`, but without any code that so many samples share that it might be
    /// one of those.
    others: Option<(f64, f64)>,
    places: Vec<Place>,
    /// Whether places were forgotten because of a few spots with such a code, and not a whole side.
    is_patchy: bool,
}

impl Seen {
    /// The second look is at one place only, so it takes the `others` of the first.
    fn new(look: &Look, others: Option<(f64, f64)>) -> Self {
        let mut codes: Vec<f64> = look.codes().flatten().copied().collect();
        codes.retain(|code| !code.is_nan());
        let range = codes.iter().fold(None, |range, &code| hull(range, Some((code, code))));
        let mut places = look.places(&[]);
        let shared = shared(range, &codes);
        let mut rest: Vec<f64> = codes.iter().copied().filter(|c| !shared.contains(c)).collect();
        let others = others.or_else(|| common(&mut rest));
        let (scattered, shared): (Vec<f64>, Vec<f64>) =
            shared.into_iter().partition(|&code| is_scattered(code, others, &codes, &places));
        if !scattered.is_empty() {
            codes.retain(|code| !scattered.contains(code));
            places = look.places(&scattered);
        }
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
            scattered,
            others,
            places,
            is_patchy: false,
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

    /// How many places have a value.
    fn filled(&self) -> usize {
        self.places.iter().filter(|place| !place.range.0.is_nan()).count()
    }

    /// Whether samples with this code are in so many separate spots that they may be everywhere,
    /// like broken pixels. One is only a speck, however few places there are.
    fn is_everywhere(&self, code: f64) -> bool {
        let has_code = self.places.iter().map(|place| f64::from(holds(place, &[code])));
        let spots = peaks(&self.places, &has_code.collect::<Vec<_>>(), 0.0).count();
        spots > 1 && SPREAD * spots > self.filled()
    }

    /// Forgets the ends on one side of the places of which something is so, and of those that touch
    /// them: their blurred edge.
    fn forget(&mut self, side: Side, is_so: impl Fn(usize, &Place) -> bool) {
        let is_beside = around(&self.places, is_so);
        let places = self.places.iter_mut().zip(is_beside);
        for (place, _) in places.filter(|(_, is_beside)| *is_beside) {
            match side {
                Side::Dark => place.dark = None,
                Side::Bright => place.bright = None,
            }
        }
    }

    /// How far the things beyond these areas are from the middle. A large thing fills many places.
    /// It counts where it is farthest: once, or more often if many of its places are equally far.
    ///
    /// Then how many there are, and how many others stand out. Each is counted in the slice and at
    /// the time point with the most of them, because the same dust may be in all.
    fn things(&self, middle: f64, noise: f64, areas: [(Side, f64); 2]) -> (Vec<f64>, [usize; 2]) {
        let mut beyond = Vec::new();
        let mut counts: BTreeMap<_, [usize; 2]> = BTreeMap::new();
        for (side, area) in areas {
            let distances = self.distances(side, middle);
            for (place, far) in peaks(&self.places, &distances, noise) {
                let mut near = place.near.iter().filter_map(|&at| distances.get(at));
                let [count, inside] = counts.entry((place.time, place.from.z)).or_default();
                if far > APART * area {
                    beyond.push(far);
                    *count += 1;
                } else if near.any(|other| APART * other < far) {
                    // The rest may be noise of the area.
                    *inside += 1;
                }
            }
        }
        let most = |[a, b]: [usize; 2], [c, d]: &[usize; 2]| [a.max(*c), b.max(*d)];
        (beyond, counts.values().fold([0, 0], most))
    }

    /// The end of the window on one side: the farthest place that is not too rare. Things are
    /// `usually` so far from the middle, and up to `reach` none is too rare.
    fn end(
        &self,
        side: Side,
        middle: f64,
        noise: f64,
        (usually, reach): (f64, f64),
    ) -> Option<Sample> {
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
            num::count(about) < SHARE * ((far - reach) / usually) * num::count(all)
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

/// The ends of a window that shows what was found in all of these looks. The first is the
/// overview.
fn ends(looks: &[&Seen], middle: f64) -> Vec<Sample> {
    // Averages have less noise. The last look is the one at full resolution.
    let noise = looks.iter().rev().map(|seen| seen.noise).find(|&noise| noise > 0.0);
    let noise = noise.unwrap_or(0.0);
    let usually = usual_distance(looks, middle, noise);
    let sides = looks.iter().flat_map(|seen| [(seen, Side::Dark), (seen, Side::Bright)]);
    sides.filter_map(|(seen, side)| seen.end(side, middle, noise, usually)).collect()
}

/// How far things usually are from the middle, and up to where none is too rare.
fn usual_distance(looks: &[&Seen], middle: f64, noise: f64) -> (f64, f64) {
    let common = looks.first().and_then(|overview| overview.common);
    let (low, high) = common.unwrap_or((middle, middle));
    let areas = [(Side::Dark, middle - low), (Side::Bright, high - middle)];
    let area = (middle - low).max(high - middle);
    // The second look goes to where something is farthest. What it finds is usual only if there
    // is nothing in the overview.
    let mut found = looks.iter().map(|seen| seen.things(middle, noise, areas));
    let first = found.find(|(things, _)| !things.is_empty());
    let (mut things, [mut count, inside]) = first.unwrap_or_default();
    // Without some of its places the overview does not say how many there are. At full resolution
    // more of the texture stands out as well, but that does not make the things rarer.
    if looks.first().is_some_and(|overview| overview.is_patchy) {
        count = found.map(|(_, [more, _])| more).fold(count, usize::max);
    }
    let half = things.len().saturating_sub(1) / 2;
    let usually = nth(&mut things, half).map_or(area, |far| far.max(area));
    // A window for things so far away darkens the areas, unless these are only noise, and what
    // stands out in them. The farther the things are, the more of them it takes.
    let most = EACH * num::count(count as u64) * area;
    let are_few = count < inside || (area > noise && usually > most);
    let usually = if are_few && count < MANY { area } else { usually };
    (usually, (USUAL * usually).max(BESIDE * area))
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
    shared.retain(|&code| is_alone(code, (low, high), codes));
    shared
}

/// Whether a code is far from the window of all others, and more samples have it than one near it.
fn is_alone(code: f64, (low, high): (f64, f64), codes: &[f64]) -> bool {
    let distance = (low - code).max(code - high);
    let near = within(codes, code, distance / 2.0);
    distance > 2.0 * (high - low) && near <= 2 * within(codes, code, 0.0)
}

/// Whether single samples everywhere have a code that is no measurement: broken pixels, or holes
/// that were filled with one number. No place is free of it, so only the other samples say what is
/// usual.
///
/// What more than one sample in [`BEYOND`] has may be the background of a mask. If the others are
/// all the same, this is a mask.
fn is_scattered(code: f64, others: Option<(f64, f64)>, codes: &[f64], places: &[Place]) -> bool {
    let has_it = around(places, |_, place| holds(place, &[code]));
    let is_free = |(place, has_it): (&Place, bool)| !has_it && !place.range.0.is_nan();
    BEYOND * within(codes, code, 0.0) < codes.len()
        && !places.iter().zip(has_it).any(is_free)
        && others.is_some_and(|others| others.0 < others.1 && is_alone(code, others, codes))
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

/// The places with a value above this one that touch none with a larger value, or the first of
/// several with the same.
fn peaks<'a>(
    places: &'a [Place],
    values: &'a [f64],
    above: f64,
) -> impl Iterator<Item = (&'a Place, f64)> {
    let all = places.iter().zip(values.iter().copied()).enumerate();
    let peaks = all.filter(move |&(i, (place, value))| {
        let is_larger = |&at: &usize| {
            values.get(at).is_some_and(|&other| other > value || (other >= value && at < i))
        };
        value > above && !place.near.iter().any(is_larger)
    });
    peaks.map(|(_, peak)| peak)
}

/// The value that has `n` smaller ones.
fn nth(values: &mut [f64], n: usize) -> Option<f64> {
    (n < values.len()).then(|| *values.select_nth_unstable_by(n, f64::total_cmp).1)
}
