//! When to draw, and how well: previews that keep up, then the exact picture.
//!
//! A pass that keeps changing is drawn at the best quality that fits into one frame.
//! Once it has been the same for a moment, its exact picture is drawn in pieces that
//! each fit into one frame, and replaces the preview when it is complete. A weak GPU needs
//! seconds for that, and draws a better preview first. How long a frame is depends on the screen.
//!
//! What fits follows from the samples that the GPU has to read, and from the time that it took
//! for those of earlier frames. That time says whether a frame was too much, but not how much
//! more would fit: a GPU with little to do lowers its clock, and then takes as long for a
//! fiftieth of the work. So as long as frames are not too long, something better is tried.
//! Nor does it say whether a quick screen shows every frame. That is seen when the GPU is not
//! ready for the next one.

mod costs;
mod effort;
mod progress;
mod quality;
mod rung;
mod screen;

use std::collections::BTreeMap;

use lens_core::{num, view::VolumeMode};

use crate::frame::{Pass, PassKind, Rect, VolumePass};
use costs::{Costs, Kind, Tally, Work};
use progress::Progress;
pub use quality::Quality;
use rung::Rung;
use screen::Screen;

/// What to draw next for one pass.
#[derive(Clone, Debug, PartialEq)]
pub enum Stroke {
    /// The whole pass at once, replacing what is there. The pass is made for this quality already,
    /// which only tests read, here and below.
    Whole(Quality),
    /// A piece of a better picture, drawn next to the present one. `last` says that it
    /// is now complete and replaces the present one.
    Piece {
        /// How well the picture is drawn.
        quality: Quality,
        /// What belongs to the piece, relative to the pass to draw.
        rects: Vec<Rect>,
        /// Whether this is the first piece of a new picture.
        first: bool,
        /// Whether this is the last piece.
        last: bool,
    },
}

/// Quality falls if all strokes of a frame take longer than this on the GPU together. A quicker
/// screen does not ask for less: a GPU with little to do may take 10 ms for anything, and
/// pictures would get ever worse, but never quicker. Its quality falls if it skips frames.
const MOST_MS: f64 = 13.5;
/// They may take half the time between two changes, up to this. Nobody can see that a picture
/// is quicker than that.
const SLOW_MS: f64 = 25.0;
/// A pass that has not changed for this long is at rest.
const REST_MS: f64 = 120.0;
/// Rounds on their way through the GPU. More would only add delay.
const IN_FLIGHT: usize = 2;
/// Shorter times say no more than that it was quick.
const LEAST_MS: f64 = 0.1;

/// Milliseconds for one viewport: those that it should take, and those that it may.
#[derive(Clone, Copy, Debug)]
struct Room {
    good: f64,
    most: f64,
    /// Whether the screen has skipped frames lately, because the GPU was not ready.
    is_behind: bool,
    /// Whether another viewport moves meanwhile.
    is_shared: bool,
}

/// What a round does for one viewport.
#[derive(Clone, Copy, Debug)]
struct Part {
    viewport: u32,
    /// Whether it draws a piece of a better picture, and not a whole one.
    is_piece: bool,
    work: Work,
    /// Milliseconds to expect.
    ms: f64,
}

/// Paces the drawing of one viewport.
#[derive(Debug, Default)]
struct Pacer {
    wanted: Option<Pass>,
    changed_at: f64,
    /// Whether anything has been drawn, be it for an earlier pass.
    is_begun: bool,
    /// Quality of the picture on screen, if it still shows the wanted pass.
    shown: Option<Quality>,
    progress: Option<Progress>,
    /// What the last better picture takes. Reports still come when it is complete.
    tally: Option<Tally>,
    rung: Rung,
}

impl Pacer {
    /// Returns whether that is something new.
    fn want(&mut self, pass: &Pass, now: f64) -> bool {
        if self.wanted.as_ref() == Some(pass) {
            return false;
        }
        self.wanted = Some(pass.clone());
        self.changed_at = now;
        self.shown = None;
        self.progress = None;
        true
    }

    fn likely(&self) -> impl Iterator<Item = Pass> {
        let qualities = self.rung.quality().into_iter().chain([Quality::EXACT]);
        self.wanted
            .iter()
            .flat_map(move |pass| qualities.clone().map(|quality| quality.apply(pass)))
    }

    fn is_exact(&self) -> bool {
        self.shown == Some(Quality::EXACT)
    }

    /// When there is something to draw, if nothing changes until then. It is at rest after
    /// `rest_ms`.
    fn wake(&self, now: f64, rest_ms: f64) -> Option<f64> {
        let pass = self.wanted.as_ref()?;
        if self.is_exact() || pass.rect.size.min_element() == 0 {
            return None;
        }
        Some(if self.shown.is_none() { now } else { now.max(self.changed_at + rest_ms) })
    }

    /// Milliseconds for the exact picture, if there is something to draw now.
    fn need(&self, now: f64, rest_ms: f64, costs: &Costs) -> Option<f64> {
        let is_due = self.wake(now, rest_ms).is_some_and(|at| at <= now);
        let pass = self.wanted.as_ref().filter(|_| is_due)?;
        Some(costs.better(Work::of(Quality::EXACT, pass)))
    }

    /// What to draw next, if anything, with the pass to draw. Nothing happens while `is_ready`
    /// says that the pass cannot be drawn yet.
    fn next(
        &mut self,
        room: Room,
        costs: &Costs,
        is_software: bool,
        is_ready: impl FnOnce(&Pass) -> bool,
    ) -> Option<(Stroke, Pass, Part)> {
        let pass = self.wanted.as_ref()?;
        let viewport = pass.id;
        let Some(shown) = self.shown else {
            // Something is shown at once, even if it is rough.
            let mut rung = self.rung;
            let quality = rung.choose(pass, room, costs)?;
            let drawn = quality.apply(pass);
            if !is_ready(&drawn) {
                return None;
            }
            (self.rung, self.shown, self.is_begun) = (rung, Some(quality), true);
            let work = Work::of(quality, pass);
            let part = Part { viewport, is_piece: false, work, ms: costs.better(work) };
            return Some((Stroke::Whole(quality), drawn, part));
        };

        let growing = self.progress.as_ref().map(|progress| progress.quality);
        let quality = growing.unwrap_or_else(|| progress::better(shown, pass, costs));
        let drawn = quality.apply(pass);
        if !is_ready(&drawn) {
            return None;
        }
        if growing.is_none() {
            self.tally = None;
        }
        let tally = self.tally.get_or_insert_with(|| Tally::new(costs.given));
        let progress = self.progress.get_or_insert_with(|| {
            Progress::new(quality, Work::of(quality, pass), &drawn, room, costs, is_software)
        });
        let (stroke, work, is_complete) = progress.advance(room, tally);
        let ms = tally.ms(work.samples).unwrap_or_else(|| costs.better(work));
        if is_complete {
            (self.shown, self.progress) = (Some(quality), None);
        }
        Some((stroke, drawn, Part { viewport, is_piece: true, work, ms }))
    }
}

/// Paces the drawing of all viewports.
#[derive(Debug, Default)]
pub struct Pacing {
    pacers: BTreeMap<u32, Pacer>,
    costs: Costs,
    screen: Screen,
    /// When something changed for the last time, and how long that was after the time before.
    changed_at: Option<f64>,
    pause: f64,
    /// On their way through the GPU, one after the other.
    running: Vec<Round>,
    is_software: bool,
    /// Whether somebody waits for the exact pictures.
    is_waited_for: bool,
}

/// Names a round until its time is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundId(u64);

/// What is drawn for one refresh of the screen, for every viewport that needs something.
#[derive(Debug)]
struct Round {
    id: RoundId,
    parts: Vec<Part>,
    /// Whether it is about something new, and not only about a better picture.
    is_moving: bool,
}

impl Pacing {
    /// With nothing to draw. `is_software` says that a processor does the work of the GPU: it
    /// divides a picture in another way, and needs other pieces.
    #[must_use]
    pub fn new(is_software: bool) -> Self {
        Self { is_software, ..Self::default() }
    }

    /// Says what the viewports should show now. Those that are not among them are forgotten.
    pub fn want(&mut self, passes: &[Pass], now: f64) {
        self.pacers.retain(|id, _| passes.iter().any(|pass| pass.id == *id));
        let mut has_changed = false;
        for pass in passes {
            has_changed |= self.pacers.entry(pass.id).or_default().want(pass, now);
        }
        if has_changed {
            self.pause = self.changed_at.map_or(0.0, |before| now - before);
            self.changed_at = Some(now);
        }
    }

    /// Says whether somebody waits for the exact pictures. Then they begin at once: nothing will
    /// change before they are there.
    pub fn hurry(&mut self, is_waited_for: bool) {
        self.is_waited_for = is_waited_for;
    }

    fn rest_ms(&self) -> f64 {
        if self.is_waited_for { 0.0 } else { REST_MS }
    }

    /// What will be drawn soon if nothing changes: previews and exact pictures.
    pub fn likely(&self) -> impl Iterator<Item = Pass> {
        self.pacers.values().flat_map(Pacer::likely)
    }

    /// One of the pictures that a volume would need with other projections: first, for each of
    /// `modes`, the one that comes at once, and then for each the exact one. `None` after the last
    /// one, and unless a volume is all that is shown.
    #[must_use]
    pub fn later(&self, modes: &[VolumeMode], place: usize) -> Option<Pass> {
        let mut pacers = self.pacers.values();
        let (pacer, None) = (pacers.next()?, pacers.next()) else { return None };
        let qualities = [pacer.rung.quality()?, Quality::EXACT];
        let quality = qualities.get(place.checked_div(modes.len())?)?;
        let mut pass = pacer.wanted.clone()?;
        let PassKind::Volume(volume) = &mut pass.kind else { return None };
        volume.mode = *modes.get(place % modes.len())?;
        volume.plane_distance = VolumePass::distance(volume.mode);
        Some(quality.apply(&pass))
    }

    /// Whether nothing has been drawn yet for a viewport that should show something, not even
    /// for an earlier pass.
    #[must_use]
    pub fn is_blank(&self, viewport: u32) -> bool {
        self.pacers.get(&viewport).is_some_and(|pacer| !pacer.is_begun)
    }

    /// Whether a picture of what a viewport should show is on screen, however rough.
    #[must_use]
    pub fn is_drawn(&self, viewport: u32) -> bool {
        self.pacers.get(&viewport).is_some_and(|pacer| pacer.shown.is_some())
    }

    /// Whether the exact picture of what a viewport should show is on screen.
    #[must_use]
    pub fn is_exact(&self, viewport: u32) -> bool {
        self.pacers.get(&viewport).is_some_and(Pacer::is_exact)
    }

    /// When to call [`next`](Self::next) again although nothing changes. `None` when all
    /// pictures are finished.
    #[must_use]
    pub fn wake(&self, now: f64) -> Option<f64> {
        let rest_ms = self.rest_ms();
        self.pacers.values().filter_map(|pacer| pacer.wake(now, rest_ms)).reduce(f64::min)
    }

    /// What to draw now, if anything: strokes, with the passes to draw. To be called once for
    /// every refresh of the screen while there is something to draw. `is_ready` tells whether a
    /// pass can be drawn. If not, its viewport keeps what it shows.
    pub fn next(
        &mut self,
        now: f64,
        mut is_ready: impl FnMut(&Pass) -> bool,
    ) -> Option<(RoundId, Vec<(Stroke, Pass)>)> {
        let rest_ms = self.rest_ms();
        let Self { pacers, costs, screen, running, is_software, .. } = self;
        screen.tick(now);
        let is_busy = running.len() >= IN_FLIGHT;
        let is_new = |pacer: &Pacer| pacer.shown.is_none() && pacer.wake(now, rest_ms).is_some();
        if pacers.values().any(is_new) {
            screen.show(!is_busy || !running.iter().all(|round| round.is_moving));
        }
        if is_busy {
            return None;
        }
        let needs = |pacer: &Pacer| pacer.need(now, rest_ms, costs);
        let mut due: Vec<_> =
            pacers.values_mut().filter_map(|pacer| Some((needs(pacer)?, pacer))).collect();
        // Everybody gets the same share. Those who need less come first, and leave the rest to
        // the others.
        due.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        let count = due.len() as u64;
        let is_moving = due.iter().any(|(_, pacer)| pacer.shown.is_none());
        let good = screen.frame_ms(is_moving);
        let most = (self.pause / 2.0).clamp(MOST_MS, SLOW_MS);
        let is_behind = screen.is_behind();
        let mut spent = 0.0;
        let (mut strokes, mut parts) =
            (Vec::with_capacity(due.len()), Vec::with_capacity(due.len()));
        for (done, (_, pacer)) in (0..).zip(&mut due) {
            let share = |ms: f64| (ms - spent).max(0.0) / num::count(count - done);
            let is_shared = is_moving && pacer.shown.is_some();
            let room = Room { good: share(good), most: share(most), is_behind, is_shared };
            if let Some((stroke, drawn, part)) =
                pacer.next(room, costs, *is_software, &mut is_ready)
            {
                spent += part.ms;
                strokes.push((stroke, drawn));
                parts.push(part);
            }
        }
        if strokes.is_empty() {
            return None;
        }
        let id = RoundId(costs.given);
        costs.given += 1;
        running.push(Round { id, parts, is_moving });
        Some((id, strokes))
    }

    /// Reports how long the GPU took for all strokes of a round.
    pub fn measured(&mut self, id: RoundId, ms: f64) {
        let Some(at) = self.running.iter().position(|round| round.id == id) else { return };
        // The GPU works in order. Nothing more will be heard of earlier ones.
        let Some(round) = self.running.drain(..=at).next_back() else { return };
        self.costs.finished = id.0 + 1;
        let expected: f64 = round.parts.iter().map(|part| part.ms).sum();
        let factor = ms.max(LEAST_MS) / expected;
        // What took longer or shorter than expected, a piece or a whole picture? Whole ones come
        // alone, too, and tell more then.
        let has_pieces = round.parts.iter().any(|part| part.is_piece);
        for kind in [Kind::Slice, Kind::Volume, Kind::ExactVolume] {
            let is_whole = |part: &&Part| !part.is_piece && part.work.kind == kind;
            let (samples, ms) =
                round.parts.iter().filter(is_whole).fold((0.0, 0.0), |(samples, ms), part| {
                    (samples + part.work.samples, ms + part.ms)
                });
            if samples > 0.0 && (!has_pieces || self.costs.is_guess(kind)) {
                self.costs.learn(kind, factor * ms / samples);
            }
        }
        for part in round.parts.iter().filter(|part| part.is_piece) {
            // The picture that a piece belongs to may have been given up for another one.
            let pacer = self.pacers.get_mut(&part.viewport);
            let tally = pacer.and_then(|pacer| pacer.tally.as_mut());
            let Some(tally) = tally.filter(|tally| tally.has(id.0)) else { continue };
            tally.learn(part.work.samples, factor * part.ms);
            self.costs.learn(part.work.kind, tally.cost());
        }
    }
}

#[cfg(test)]
mod tests;
