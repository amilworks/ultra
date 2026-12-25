//! Better pictures, which are drawn in pieces.

use lens_core::glam::UVec2;

use super::{
    Room, Stroke,
    costs::{Costs, Tally, Work},
    effort::{Effort, Piece},
    quality::{LADDER, Quality},
};
use crate::frame::Pass;

/// An exact picture that takes longer than this comes after a better preview.
const SOON_MS: f64 = 400.0;
/// How many times longer than the picture on screen the next one may take, if that is more.
const LEAP: f64 = 8.0;
/// A better preview is worth it if it takes this many times longer than the picture on screen,
/// and the exact one this many times longer again.
const WORTH: f64 = 4.0;
/// The least share of a picture in one round, however little time seems to be left for it.
const LEAST_SHARE: f64 = 1.0 / 480.0;
/// Rounds with the same share before a larger one is tried that does not seem to fit, and how
/// many times larger that is.
const PATIENCE: u32 = 4;
const MORE: f64 = 1.5;
/// A share that fits is taken at once if it is so many times larger. If less were enough, every
/// round would be a little larger than the one before, and nothing would ever be tried.
const CLEARLY: f64 = 1.2;
/// So many times larger than the last rounds is the most that is taken at once.
const LEAP_OF_SHARE: f64 = 4.0;
/// At least half of a round is for what it carries, or so many milliseconds if that is less.
const WORTH_MS: f64 = 50.0;

/// The quality of the next picture of a pass at rest. That is the exact one, unless somebody
/// would look at a rough one for long.
pub(super) fn better(shown: Quality, pass: &Pass, costs: &Costs) -> Quality {
    let ms = |quality| costs.better(Work::of(quality, pass));
    let (least, exact) = (ms(shown), ms(Quality::EXACT));
    let limit = f64::max(SOON_MS, LEAP * least);
    if exact <= limit {
        return Quality::EXACT;
    }
    let is_worth_it = |ms| ms >= WORTH * least && ms <= exact / WORTH;
    let mut previews = LADDER.into_iter().filter(|quality| ms(*quality) <= limit);
    previews.find(|quality| is_worth_it(ms(*quality))).unwrap_or(Quality::EXACT)
}

/// A better picture that is not complete.
#[derive(Clone, Debug)]
pub(super) struct Progress {
    pub(super) quality: Quality,
    /// The work for the whole picture, and how it is spread over it.
    whole: Work,
    effort: Effort,
    /// Where the next piece begins: the column in a stretch, and the number of the stretch.
    next: UVec2,
    /// The share of the work that a round should carry.
    share: f64,
    /// Rounds since the share has changed.
    calm: u32,
}

impl Progress {
    /// Begins a picture. `drawn` is the pass that is really drawn.
    pub(super) fn new(
        quality: Quality,
        whole: Work,
        drawn: &Pass,
        room: Room,
        costs: &Costs,
        is_software: bool,
    ) -> Self {
        // What previews tell about the exact picture is a guess.
        let careful = if costs.is_guess(whole.kind) { 0.25 } else { 1.0 };
        let share = (careful * room.good / costs.expected(whole)).max(LEAST_SHARE);
        let effort = Effort::of(drawn, share, is_software);
        Self { quality, whole, effort, next: UVec2::ZERO, share, calm: 0 }
    }

    /// Chooses how much the next round carries: as much as fits. But it only becomes less if
    /// rounds take too long, and sometimes more is tried. Otherwise pieces would get ever
    /// smaller on a GPU that lowers its clock, and stay small on one that needs a while for
    /// however little.
    fn choose(&mut self, room: Room, tally: &Tally) {
        self.calm = self.calm.saturating_add(1);
        let Some(ms) = tally.ms(self.share * self.whole.samples) else { return };
        // Whatever moves meanwhile has to wait for the whole round.
        let least = if room.is_shared { 0.0 } else { tally.least() };
        let worth = least.min(WORTH_MS);
        let (good, most) = (room.good.max(least + worth), room.most.max(least + 2.0 * worth));
        let fitting = tally.fitting(good).min(LEAP_OF_SHARE * tally.usual()) / self.whole.samples;
        let fitting = fitting.max(LEAST_SHARE);
        if fitting > CLEARLY * self.share || (fitting < self.share && ms > most) {
            (self.share, self.calm) = (fitting, 0);
        } else if self.calm >= PATIENCE && !room.is_shared {
            (self.share, self.calm) = (MORE * self.share, 0);
        }
    }

    /// The next piece and its work, and whether the picture is then complete.
    pub(super) fn advance(&mut self, room: Room, tally: &Tally) -> (Stroke, Work, bool) {
        self.choose(room, tally);
        let Piece { rects, share, next } = self.effort.piece(self.next, self.share);
        let (first, last) = (self.next == UVec2::ZERO, next.is_none());
        self.next = next.unwrap_or_default();
        let work = Work { samples: self.whole.samples * share, ..self.whole };
        (Stroke::Piece { quality: self.quality, rects, first, last }, work, last)
    }
}
