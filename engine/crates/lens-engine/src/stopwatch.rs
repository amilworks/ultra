//! How long the GPU takes for a round of strokes.
//!
//! It does not say so. It only reports that it is done with everything it was given so far, and
//! a browser passes that on some milliseconds later. So there are two reports, one from before
//! the round and one from after it: both are late, and the time between them is right.
//!
//! Two things can make them come together, and a long round would then look short. Without a
//! graphics card, the round itself holds up the browser. And Safari lets the thread wait after a
//! tick until the GPU has drawn the canvas, so that nobody hears the first report in time.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, PoisonError},
};

use lens_plan::pacing::RoundId;

/// If a round was the next one for longer than this before the report of its end came, then this
/// is the time that counts. No browser needs so long to pass on a report.
const LONG_MS: f64 = 250.0;
/// If the thread could not hear anything for longer than this, the first report says nothing, and
/// it counts how long the GPU has had the round.
const DEAF_MS: f64 = 3.0;

/// Rounds on their way through the GPU, in the order they were given to it.
#[derive(Debug, Default)]
pub(crate) struct Stopwatch {
    running: VecDeque<(RoundId, Arc<Mutex<Times>>)>,
    /// When the last one was finished.
    free_at: f64,
}

/// When the GPU was given a round, when it began and when it finished it, once that is known.
#[derive(Clone, Copy, Debug, Default)]
struct Times {
    given: f64,
    /// When the thread could hear reports again.
    heard: Option<f64>,
    begin: Option<f64>,
    end: Option<f64>,
}

impl Stopwatch {
    /// Starts timing a round that the GPU is given now. The returned function has to be called
    /// when it begins the round, and again when it has finished it, with the time as an argument.
    pub(crate) fn start(
        &mut self,
        round: RoundId,
        now: f64,
    ) -> impl Fn(f64) + Clone + Send + 'static {
        let times = Arc::new(Mutex::new(Times { given: now, ..Times::default() }));
        self.running.push_back((round, Arc::clone(&times)));
        move |now| {
            let mut times = times.lock().unwrap_or_else(PoisonError::into_inner);
            if times.begin.is_none() { times.begin = Some(now) } else { times.end = Some(now) }
        }
    }

    /// The thread hears now what the GPU reports. To be called when it is free after a tick.
    pub(crate) fn listen(&mut self, now: f64) {
        for (_, times) in &self.running {
            times.lock().unwrap_or_else(PoisonError::into_inner).heard.get_or_insert(now);
        }
    }

    /// Rounds that have finished since the last call, with their milliseconds.
    pub(crate) fn take(&mut self) -> Vec<(RoundId, f64)> {
        let span = |times: &Mutex<Times>, free_at: f64| {
            let Times { given, heard, begin, end } =
                *times.lock().unwrap_or_else(PoisonError::into_inner);
            let (begin, end) = (begin?, end?);
            let waited = end - f64::max(given, free_at);
            let is_deaf = heard.is_some_and(|heard| heard - given > DEAF_MS);
            let ms = if is_deaf || waited > LONG_MS { waited } else { end - begin };
            Some((f64::max(ms, 0.0), end))
        };
        // Nothing more will be heard of a round that began before one that is finished.
        let last = self.running.iter().rposition(|(_, times)| span(times, 0.0).is_some());
        let mut finished = Vec::new();
        for (round, times) in self.running.drain(..last.map_or(0, |last| last + 1)) {
            let Some((ms, end)) = span(&times, self.free_at) else { continue };
            self.free_at = end;
            finished.push((round, ms));
        }
        finished
    }

    /// Whether the GPU is still busy with a round.
    pub(crate) fn is_running(&self) -> bool {
        !self.running.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lens_core::{
        Axis, BrickShape, Layout,
        color::Rgb,
        glam::{DVec2, UVec2},
        view::{Mixing, Projection},
    };
    use lens_plan::{
        frame::{Filter, Pass, PassKind, PlaneGrid, PlanePass, Rect},
        pacing::Pacing,
    };

    fn rounds() -> [RoundId; 2] {
        let mut pacing = Pacing::default();
        [1, 2].map(|width| {
            let size = UVec2::new(width, 1);
            let pass = Pass {
                id: 1,
                rect: Rect { min: UVec2::ZERO, size },
                background: Rgb::BLACK,
                pending: Rgb::BLACK,
                brick: BrickShape::planar(Axis::Z),
                windows: Vec::new(),
                pages: Vec::new(),
                channels: Vec::new(),
                mixing: Mixing::Add,
                labels: false,
                no_data: None,
                filter: Filter::Linear,
                kind: PassKind::Plane(PlanePass {
                    layout: Layout::stored(Axis::Z),
                    base: PlaneGrid { corner: DVec2::ZERO, step: DVec2::ONE, size },
                    levels: Vec::new(),
                    projection: Projection::Maximum,
                    every: 1,
                }),
            };
            pacing.want(&[pass], 0.0);
            pacing.next(0.0, |_| true).unwrap().0
        })
    }

    #[test]
    fn neither_waiting_nor_the_way_of_a_report_counts() {
        let mut watch = Stopwatch::default();
        let [first, second] = rounds();
        let (report_first, report_second) = (watch.start(first, 0.0), watch.start(second, 0.0));
        report_first(3.0);
        report_first(13.0);
        assert_eq!(watch.take(), [(first, 10.0)]);
        assert!(watch.is_running());
        report_second(13.0);
        assert_eq!(watch.take(), []);
        report_second(17.0);
        assert_eq!(watch.take(), [(second, 4.0)]);
        assert!(!watch.is_running());
    }

    #[test]
    fn reports_that_were_held_up_do_not_make_a_round_short() {
        let mut watch = Stopwatch::default();
        let [first, second] = rounds();
        let (report_first, report_second) = (watch.start(first, 5.0), watch.start(second, 15.0));
        // The first round took a second, and the browser could not say anything meanwhile.
        for _ in 0..2 {
            report_first(1005.0);
        }
        for now in [1005.1, 1006.0] {
            report_second(now);
        }
        assert_eq!(watch.take(), [(first, 1000.0), (second, 1006.0 - 1005.1)]);
        // Reports that come together say little, but no browser is that slow.
        let report = watch.start(first, 2000.0);
        report(2100.0);
        report(2100.0);
        assert_eq!(watch.take(), [(first, 0.0)]);
    }

    #[test]
    fn a_thread_that_waits_for_the_gpu_does_not_make_a_round_short() {
        let mut watch = Stopwatch::default();
        let [first, second] = rounds();
        // The thread is free at once, and the reports are late.
        let report = watch.start(first, 0.0);
        watch.listen(0.5);
        // The next tick says so, too, and this changes nothing.
        watch.listen(9.0);
        report(16.0);
        report(17.0);
        assert_eq!(watch.take(), [(first, 1.0)]);
        // It has to wait until everything is drawn.
        let report = watch.start(second, 20.0);
        for now in [48.0, 60.0] {
            watch.listen(now);
        }
        report(48.0);
        report(49.0);
        assert_eq!(watch.take(), [(second, 29.0)]);
    }

    #[test]
    fn a_missing_report_holds_nothing_up() {
        let mut watch = Stopwatch::default();
        let [first, second] = rounds();
        let (_, report) = (watch.start(first, 0.0), watch.start(second, 0.0));
        report(1.0);
        report(3.0);
        assert_eq!(watch.take(), [(second, 2.0)]);
        assert!(!watch.is_running());
    }
}
