//! What the GPU is known to take for the samples of a picture.

use super::{Quality, screen::FRAME_MS};
use crate::frame::{Pass, PassKind};

/// Milliseconds for a million samples on a weak GPU. Every GPU is taken for one until it has
/// drawn something. A system takes the GPU away from a page that uses it for seconds.
const ASSUMED: f64 = FRAME_MS / 32.0;
/// The part of a preview's cost that a sample of the exact picture takes at least. If more has
/// come into view since the last exact picture, only previews tell.
const LEAST_PART: f64 = 0.2;

/// Programs that need different times for a sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Kind {
    Slice,
    /// With the GPU's own filter.
    Volume,
    /// The program itself blends eight samples.
    ExactVolume,
}

/// What a stroke makes the GPU do.
#[derive(Clone, Copy, Debug)]
pub(super) struct Work {
    pub(super) kind: Kind,
    /// Millions of samples.
    pub(super) samples: f64,
}

impl Work {
    pub(super) fn of(quality: Quality, pass: &Pass) -> Self {
        let kind = match pass.kind {
            PassKind::Plane(_) => Kind::Slice,
            PassKind::Volume(_) if quality.is_preview => Kind::Volume,
            PassKind::Volume(_) => Kind::ExactVolume,
        };
        Self { kind, samples: quality.work(pass) }
    }
}

/// Milliseconds for a million samples, the last two times that they were measured.
///
/// A single time says little. The GPU may have compiled a program first, worked for somebody
/// else, or lowered its clock too far. And reports are not exact. So the better time decides
/// whether something was too much, and the worse one whether there is room for more.
#[derive(Clone, Copy, Debug)]
pub(super) struct Cost([f64; 2]);

impl Cost {
    pub(super) fn better(self) -> f64 {
        self.0[0].min(self.0[1])
    }

    pub(super) fn worse(self) -> f64 {
        self.0[0].max(self.0[1])
    }

    /// The same after one more measurement.
    pub(super) fn then(self, cost: f64) -> Self {
        Self([self.0[1], cost])
    }
}

/// What pictures of every kind take.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Costs {
    slice: Option<Cost>,
    volume: Option<Cost>,
    exact_volume: Option<Cost>,
    /// Rounds that the GPU has been given so far, and those that it has finished.
    pub(super) given: u64,
    pub(super) finished: u64,
}

impl Costs {
    #[cfg(test)]
    pub(super) fn uniform(volume: f64, exact_volume: f64) -> Self {
        let [volume, exact_volume] = [volume, exact_volume].map(|cost| Some(Cost([cost; 2])));
        Self { volume, exact_volume, ..Self::default() }
    }

    /// Whether nothing of this kind has been measured yet.
    pub(super) fn is_guess(&self, kind: Kind) -> bool {
        match kind {
            Kind::Slice => self.slice.is_none(),
            Kind::Volume => self.volume.is_none(),
            Kind::ExactVolume => self.exact_volume.is_none(),
        }
    }

    pub(super) fn of(&self, kind: Kind) -> Cost {
        let known = match kind {
            Kind::Slice => self.slice,
            Kind::Volume => self.volume.or(self.exact_volume),
            Kind::ExactVolume => self.exact_volume.or(self.volume),
        };
        known.unwrap_or(Cost([ASSUMED; 2]))
    }

    /// Milliseconds, going by the better picture.
    pub(super) fn better(&self, work: Work) -> f64 {
        self.of(work.kind).better() * work.samples
    }

    /// Milliseconds, going by the worse picture.
    pub(super) fn worse(&self, work: Work) -> f64 {
        self.of(work.kind).worse() * work.samples
    }

    /// Milliseconds to expect for a better picture that is drawn in pieces.
    pub(super) fn expected(&self, whole: Work) -> f64 {
        let least = match whole.kind {
            Kind::ExactVolume => LEAST_PART * self.better(Work { kind: Kind::Volume, ..whole }),
            Kind::Slice | Kind::Volume => 0.0,
        };
        self.better(whole).max(least)
    }

    /// A picture of this kind took so long for a million samples.
    pub(super) fn learn(&mut self, kind: Kind, cost: f64) {
        let next = Some(self.of(kind).then(cost));
        match kind {
            Kind::Slice => self.slice = next,
            Kind::Volume => self.volume = next,
            Kind::ExactVolume => self.exact_volume = next,
        }
    }

    /// Whether something has not been measured yet that was tried after so many rounds. What is
    /// known from before says that it takes too long, but perhaps the GPU has only lowered its
    /// clock.
    pub(super) fn is_open(&self, tried_after: Option<u64>) -> bool {
        tried_after.is_some_and(|rounds| self.finished < rounds + 2)
    }
}

/// How much a round counts beside all those before it.
const NEWS: f64 = 0.35;
/// The sizes of rounds have to differ by this part of their average, or they do not tell what
/// depends on the size.
const DIFFERENT: f64 = 0.15;
/// A round counts as so many times longer than expected at most, or as so many milliseconds if
/// that is more. Somebody else may have used the GPU for a moment.
const SURPRISE: f64 = 3.0;
const SURPRISE_MS: f64 = 40.0;

/// What the pieces of one picture take: some time however little they carry, and more for more
/// samples. A ray is followed step by step, and the longest one may take longer than a frame all
/// alone. Then smaller pieces are not quicker, there are only more of them.
///
/// Both follow from the straight line that fits the sizes and times of the last rounds best.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tally {
    /// Rounds that the GPU had been given before the first piece.
    since: u64,
    /// Rounds that have been measured.
    rounds: u32,
    /// An average round: millions of samples, and milliseconds. The last ones count most, here
    /// and below.
    size: f64,
    time: f64,
    /// The variance of the sizes, and the covariance of sizes and times.
    spread: f64,
    slope: f64,
    /// Milliseconds that a round takes however little it carries.
    least: f64,
}

impl Tally {
    pub(super) fn new(since: u64) -> Self {
        Self { since, rounds: 0, size: 0.0, time: 0.0, spread: 0.0, slope: 0.0, least: 0.0 }
    }

    /// Whether a round was given after the first piece, or with it.
    pub(super) fn has(&self, round: u64) -> bool {
        round >= self.since
    }

    /// Milliseconds that a round takes however little it carries.
    pub(super) fn least(&self) -> f64 {
        self.least
    }

    /// Millions of samples in an average round, or 0 before the first one.
    pub(super) fn usual(&self) -> f64 {
        self.size
    }

    /// Milliseconds to expect for a round, once there has been one.
    pub(super) fn ms(&self, samples: f64) -> Option<f64> {
        let more = (self.time - self.least) * samples / self.size;
        (self.rounds > 0).then_some(self.least + more)
    }

    /// Millions of samples for a round of so many milliseconds.
    pub(super) fn fitting(&self, ms: f64) -> f64 {
        self.size * (ms - self.least) / (self.time - self.least).max(1e-9)
    }

    /// Milliseconds for a million samples.
    pub(super) fn cost(&self) -> f64 {
        self.time / self.size
    }

    /// Pieces with so many samples took so long.
    pub(super) fn learn(&mut self, samples: f64, ms: f64) {
        let expected = self.ms(samples).unwrap_or(f64::INFINITY);
        // A single round gives way to a much quicker one: without a graphics card, a program is
        // compiled when it draws for the first time.
        if self.rounds <= 1 && SURPRISE * ms < expected {
            (self.rounds, self.size, self.time) = (1, samples, ms);
            return;
        }
        self.rounds = self.rounds.saturating_add(1);
        let ms = ms.min(f64::max(SURPRISE * expected, SURPRISE_MS));
        let (more, longer) = (samples - self.size, ms - self.time);
        self.size += NEWS * more;
        self.time += NEWS * longer;
        self.spread = (1.0 - NEWS) * (self.spread + NEWS * more * more);
        self.slope = (1.0 - NEWS) * (self.slope + NEWS * more * longer);
        if self.spread > (DIFFERENT * self.size).powi(2) {
            self.least = self.time - self.slope / self.spread * self.size;
        }
        self.least = self.least.clamp(0.0, self.time);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is known after rounds with so many samples that took so long.
    fn after(rounds: &[(f64, f64)]) -> Tally {
        let mut tally = Tally::new(0);
        for (samples, ms) in rounds {
            tally.learn(*samples, *ms);
        }
        tally
    }

    #[track_caller]
    fn assert_near(value: f64, expected: f64) {
        assert!((value - expected).abs() < 1e-6, "{value} instead of {expected}");
    }

    #[test]
    fn rounds_of_different_sizes_tell_what_a_round_takes_at_least() {
        let round = |size: f64| (size, 10.0 + 3.0 * size);
        let known = after(&[1.0, 1.0, 2.0, 4.0].map(round));
        assert_near(known.least(), 10.0);
        assert_near(known.ms(8.0).unwrap(), 34.0);
        assert_near(known.fitting(34.0), 8.0);
        // Rounds of the same size do not tell it, but they do not say anything else either.
        assert_near(after(&[round(1.0); 8]).least(), 0.0);
        let later = [1.0, 1.0, 2.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0].map(round);
        assert_near(after(&later).least(), 10.0);
        // Not even if they take no longer than that.
        assert_near(after(&[(1.0, 5.0), (4.0, 20.0)]).least(), 0.0);
    }

    #[test]
    fn more_never_seems_to_take_less() {
        // By chance, the larger one was quicker. Later, the GPU works faster.
        let slow = [1.0, 2.0, 4.0, 4.0].map(|size| (size, 10.0 + 3.0 * size));
        let quicker = [slow, [(4.0, 5.0); 4], [(4.0, 5.0); 4]].concat();
        for rounds in [&[(1.0, 20.0), (2.0, 10.0)][..], &quicker] {
            let tally = after(rounds);
            let [little, much] = [1.0, 8.0].map(|size| tally.ms(size).unwrap());
            assert!(0.0 < little && little <= much, "{little} and {much}: {tally:?}");
        }
        // It never takes less than nothing either.
        let tally = after(&[(1.0, 1.0), (2.0, 9.0), (3.0, 30.0)]);
        assert!(tally.least() >= 0.0 && tally.ms(0.01).unwrap() > 0.0, "{tally:?}");
    }

    #[test]
    fn a_surprise_does_not_change_everything() {
        let usual = [(1.0, 5.0); 6];
        let next = |ms: f64| after(&[&usual[..], &[(1.0, ms)]].concat()).ms(1.0).unwrap();
        // It may be true if it is not too long.
        assert_near(next(35.0), 5.0 + NEWS * 30.0);
        assert_near(next(500.0), 5.0 + NEWS * 35.0);
        // The first one is no surprise yet, but it gives way.
        assert_near(after(&[(1.0, 1000.0)]).cost(), 1000.0);
        assert_near(after(&[(1.0, 1000.0), (1.0, 10.0)]).cost(), 10.0);
        assert_near(after(&[(1.0, 1000.0), (1.0, 800.0)]).cost(), 1000.0 - NEWS * 200.0);
    }
}
