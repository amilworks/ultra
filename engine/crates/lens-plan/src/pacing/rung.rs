//! The quality of previews.

use super::{
    Room,
    costs::{Costs, Work},
    quality::{LADDER, Quality},
};
use crate::frame::Pass;

/// The place on the ladder down to which quality falls because the screen skips frames: a good
/// half of the resolution. More frames than sixty in a second are worth no more.
const QUICK_ENOUGH: usize = 7;
/// Frames in a row that must not be too long before quality rises, and how many that become if
/// something better proves to be too much again and again.
const PATIENCE: u32 = 4;
const MOST_PATIENCE: u32 = 128;
/// What seems to be too much is tried if it is at most this many times the work.
const STEP: f64 = 2.0;

/// The quality of previews.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rung {
    /// Its place on the ladder.
    at: usize,
    /// Set if this quality is only a try, which did not seem to fit: rounds before it.
    tried_after: Option<u64>,
    /// Whether it was worse before.
    has_risen: bool,
    /// Pictures with this quality.
    calm: u32,
    /// How many of them it takes until something is tried that does not seem to fit.
    patience: u32,
}

impl Default for Rung {
    fn default() -> Self {
        Self { at: 0, tried_after: None, has_risen: false, calm: 0, patience: PATIENCE }
    }
}

impl Rung {
    pub(super) fn quality(&self) -> Option<Quality> {
        LADDER.get(self.at).copied()
    }

    /// Chooses the quality of the next picture. It falls as soon as it is too much, and rises
    /// step by step.
    pub(super) fn choose(&mut self, pass: &Pass, room: Room, costs: &Costs) -> Option<Quality> {
        let ladder = LADDER.map(|quality| Work::of(quality, pass));
        let now = *ladder.get(self.at)?;
        let last = ladder.len() - 1;
        let best = |fits: &dyn Fn(&Work) -> bool| ladder.iter().position(fits).unwrap_or(last);
        let good = best(&|work| costs.worse(*work) <= room.good);
        let limit = best(&|work| costs.better(*work) <= room.most);
        // That frames are skipped may still be due to the quality before this one.
        let is_too_much = room.is_behind && self.calm >= PATIENCE && costs.better(now) > room.good;
        let limit = limit.max(if is_too_much { QUICK_ENOUGH.min(self.at + 1) } else { 0 });
        self.calm = self.calm.saturating_add(1);
        let is_open = costs.is_open(self.tried_after);
        if costs.is_guess(now.kind) {
            // What is measured next replaces a guess.
            *self = Self { at: good, calm: PATIENCE, ..Self::default() };
        } else if self.at < limit && !is_open {
            // If a better quality was too much again, it waits for longer.
            let patience = if self.has_risen { self.patience * 2 } else { self.patience };
            let patience = patience.min(MOST_PATIENCE);
            *self = Self { at: limit, patience, ..Self::default() };
        } else if self.at > 0 && !is_open {
            let better = *ladder.get(self.at - 1)?;
            let is_due = self.calm >= if good < self.at { PATIENCE } else { self.patience };
            let fits = costs.worse(better) <= room.most;
            let is_small = better.samples <= now.samples * STEP;
            if is_due && (fits || is_small && costs.worse(now) <= room.most) {
                // The last step was not too much.
                let patience = if self.has_risen { PATIENCE } else { self.patience };
                let tried_after = (!fits).then_some(costs.given);
                let at = good.min(self.at - 1);
                *self = Self { at, tried_after, has_risen: true, calm: 0, patience };
            }
        }
        self.quality()
    }
}
