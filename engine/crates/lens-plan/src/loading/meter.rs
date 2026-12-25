//! What the answers so far tell about the line to the server: how much it brings, and how
//! long the way is.

use std::collections::VecDeque;

use lens_core::num;

/// The rate is measured over at least this much time with requests in progress.
const SAMPLE_MS: f64 = 100.0;
/// Longer than this between two looks, and nobody was watching. The page was hidden, or the
/// computer was asleep.
const PAUSE_MS: f64 = 1000.0;
/// So many answers are remembered. Before them, somebody may have sat at another place.
const ANSWERS: usize = 32;

/// What the server has sent for a request.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sent {
    /// Its decoded size, without what was in a cache.
    pub(crate) bytes: u64,
    /// How long the server took to begin with the quickest answer, if somebody has measured it.
    pub(crate) after_ms: Option<f64>,
}

#[derive(Debug, Default)]
pub(super) struct Meter {
    /// Bytes per millisecond.
    rate: Option<f64>,
    /// What the server has sent since the last measurement,
    bytes: u64,
    /// how long the slowest of these answers was on its way,
    slowest_ms: f64,
    /// and how long the server was sending.
    busy_ms: f64,
    /// Whether anything has arrived since the last look.
    has_news: bool,
    /// The last look, if requests were in progress then, or when their answers begin.
    busy_at: Option<f64>,
    /// How long the server took to begin with each of the last answers.
    waits: VecDeque<f64>,
}

impl Meter {
    /// To be looked at so often while requests are in progress.
    pub(super) const LOOK_MS: f64 = PAUSE_MS / 2.0;

    /// Requests are in progress, the oldest since `started`. Until its answer begins, nothing
    /// arrives, however much the line could bring.
    pub(super) fn is_busy(&mut self, now: f64, started: f64) {
        self.busy_at = Some(now.max(started + self.trip_ms()));
    }

    /// A request has been answered after this time.
    pub(super) fn arrived(&mut self, sent: Sent, ms: f64) {
        if let Some(ms) = sent.after_ms {
            if self.waits.len() == ANSWERS {
                self.waits.pop_front();
            }
            self.waits.push_back(ms.max(0.0));
        }
        self.bytes = self.bytes.saturating_add(sent.bytes);
        if self.bytes == 0 {
            // So far, time went by with answers from a cache.
            return self.begin();
        }
        self.slowest_ms = self.slowest_ms.max(ms - self.trip_ms());
        self.has_news = true;
    }

    pub(super) fn look(&mut self, now: f64) {
        let has_news = std::mem::take(&mut self.has_news);
        let Some(ms) = self.busy_at.take().map(|at| now - at) else { return };
        if ms > PAUSE_MS {
            self.begin();
            return;
        }
        self.busy_ms += ms.max(0.0);
        // Answers arrive as a whole. So a measurement goes from one of them to another, and as
        // some share the line and come together, long after most of their bytes, it lasts as
        // long as the slowest of them.
        if !has_news || self.busy_ms < self.slowest_ms.max(SAMPLE_MS) {
            return;
        }
        let sample = num::count(self.bytes) / self.busy_ms;
        // Up at once, down slowly: a gap says little about the line.
        self.rate = Some(self.rate.map_or(sample, |rate| sample.max(rate * 0.8 + sample * 0.2)));
        self.begin();
    }

    /// Begins another measurement.
    fn begin(&mut self) {
        (self.bytes, self.slowest_ms, self.busy_ms) = (0, 0.0, 0.0);
    }

    /// What arrives in this time, in bytes, between two limits.
    pub(super) fn brings(&self, ms: f64, least: u64, most: u64) -> u64 {
        let bytes = self.rate.map_or(0.0, |rate| rate * ms);
        let bytes = if bytes < num::count(most) { u64::from(num::ceil_u32(bytes)) } else { most };
        bytes.max(least).min(most)
    }

    /// How long the server needs for so many bytes, if that is known.
    pub(super) fn takes_ms(&self, bytes: u64) -> Option<f64> {
        self.rate.map(|rate| num::count(bytes) / rate)
    }

    /// How long a request goes to the server and back: as long as the quickest answer took to
    /// begin. The others had to wait behind each other.
    pub(super) fn trip_ms(&self) -> f64 {
        self.waits.iter().copied().reduce(f64::min).unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn sent(bytes: u64, after_ms: Option<f64>) -> Sent {
        Sent { bytes, after_ms }
    }

    /// A meter that knows how much a line brings, in bytes per millisecond, but not how long it is.
    fn meter(rate: u64) -> Meter {
        let mut meter = Meter::default();
        meter.is_busy(0.0, 0.0);
        meter.arrived(sent(rate * 200, None), 200.0);
        meter.look(200.0);
        meter
    }

    #[test]
    fn the_quickest_answer_tells_how_far_away_the_server_is() {
        let mut meter = meter(1000);
        assert_eq!(meter.trip_ms(), 0.0, "nobody has measured it");
        for ms in [500.0, 310.0, 340.0] {
            // On a slow line, large answers take long to arrive.
            meter.arrived(sent(1_000_000, Some(ms)), 5000.0);
        }
        assert_eq!(meter.trip_ms(), 310.0);
        assert_eq!(meter.brings(10.0, 0, 1 << 20), 10_000);
        assert_eq!(meter.brings(10.0, 20_000, 1 << 20), 20_000);
        assert_eq!(meter.brings(1e9, 0, 1 << 20), 1 << 20);
    }

    #[test]
    fn a_line_that_gets_longer_is_noticed_after_a_while() {
        let mut meter = Meter::default();
        for ms in [10.0].into_iter().chain([150.0; ANSWERS - 1]) {
            meter.arrived(sent(1000, Some(ms)), 200.0);
        }
        assert_eq!(meter.trip_ms(), 10.0);
        meter.arrived(sent(1000, Some(150.0)), 200.0);
        assert_eq!(meter.trip_ms(), 150.0);
    }

    /// Three requests that begin together share the line, and the last two end together.
    #[test]
    fn answers_that_share_the_line_do_not_make_it_faster() {
        let mut meter = Meter::default();
        for round in 0..4 {
            for now in (0..=1600_u32).step_by(16) {
                let answers = [(100_000, 288), (2_000_000, 1440), (1_000_000, 1584)];
                for (bytes, _) in answers.into_iter().filter(|(_, ms)| *ms == now) {
                    meter.arrived(sent(bytes, None), f64::from(now));
                }
                let at = f64::from(round * 1600 + now);
                meter.look(at);
                meter.is_busy(at, at);
            }
            let second = meter.brings(1000.0, 0, 1 << 30);
            assert!(second < 2_300_000, "{second} instead of 1,940,000 bytes in a second");
            assert!(round == 0 || second > 1_500_000, "{second} bytes in a second");
        }
    }

    /// One request after the other to a distant server: the line is idle for half of the time.
    #[test]
    fn the_time_until_an_answer_begins_does_not_make_the_line_slower() {
        let mut meter = Meter::default();
        for round in 0..6 {
            let start = f64::from(round) * 400.0;
            meter.is_busy(start, start);
            meter.arrived(sent(2_000_000, Some(200.0)), 400.0);
            meter.look(start + 400.0);
        }
        let second = meter.brings(1000.0, 0, 1 << 30);
        assert!((9_900_000..=10_100_000).contains(&second), "{second} bytes in a second");
    }

    /// Requests overlap, so that each takes longer than the time from one answer to the next.
    #[test]
    fn a_look_between_two_answers_says_nothing() {
        let mut meter = Meter::default();
        for now in (0..=6000_u32).step_by(50) {
            let at = f64::from(now);
            if now > 0 && now % 300 == 0 {
                meter.arrived(sent(3_000_000, Some(20.0)), 420.0);
            }
            meter.look(at);
            meter.is_busy(at, at - 420.0);
            let second = meter.brings(1000.0, 0, 1 << 30);
            assert!(now < 600 || second < 10_100_000, "{second} bytes in a second after {now} ms");
        }
    }

    /// The page was hidden for an hour, and answers went on arriving.
    #[test]
    fn what_arrives_while_nobody_looks_says_nothing_about_the_line() {
        let mut meter = meter(1000);
        meter.is_busy(200.0, 200.0);
        meter.arrived(sent(50_000_000, None), 3_000_000.0);
        meter.look(3_600_000.0);
        assert_eq!(meter.brings(1.0, 0, 1 << 20), 1000);
        meter.is_busy(3_600_000.0, 3_600_000.0);
        meter.arrived(sent(600_000, None), 200.0);
        meter.look(3_600_200.0);
        assert_eq!(meter.brings(1.0, 0, 1 << 20), 3000, "and then the line is measured again");
    }

    #[test]
    fn a_gap_makes_the_line_only_a_little_slower() {
        let mut meter = meter(1000);
        meter.is_busy(200.0, 200.0);
        meter.arrived(sent(20_000, None), 200.0);
        meter.look(400.0);
        assert_eq!(meter.brings(1.0, 0, 1 << 20), 820);
    }

    /// Somebody opens a file again. The first of it is in the browser's cache.
    #[test]
    fn answers_from_a_cache_say_nothing_about_the_line() {
        let mut meter = Meter::default();
        let mut now = 0.0;
        let mut step = |meter: &mut Meter, answer, ms| {
            meter.is_busy(now, now);
            now += ms;
            meter.arrived(answer, ms);
            meter.look(now);
        };
        for _ in 0..50 {
            step(&mut meter, sent(0, None), 5.0);
        }
        assert_eq!((meter.trip_ms(), meter.brings(1000.0, 0, 1 << 30)), (0.0, 0));
        step(&mut meter, sent(1_000_000, Some(40.0)), 500.0);
        let second = meter.brings(1000.0, 0, 1 << 30);
        assert!((1_900_000..=2_000_000).contains(&second), "{second} bytes in a second");
        assert_eq!(meter.trip_ms(), 40.0);
    }
}
