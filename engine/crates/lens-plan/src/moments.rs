//! Which time point and which slices are on screen while others load.
//!
//! Somebody who scrubs asks for more than can arrive. The picture then moves on to the
//! newest moment that has arrived, instead of waiting for the last one or showing holes.

use std::collections::VecDeque;

use lens_core::{
    Axis, SourceInfo,
    glam::IVec3,
    num,
    view::{Playing, View},
};
use serde::Serialize;

/// A time point and the slices through the focus.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Moment {
    /// The time point.
    pub time: u32,
    /// The slice across each axis, in level-0 samples.
    pub slices: IVec3,
}

impl Moment {
    /// What a view asks for.
    pub(crate) fn of(info: &SourceInfo, view: &View) -> Self {
        let last = num::to_ivec3(info.size()) - 1;
        Self {
            time: view.time.min(info.times.saturating_sub(1)),
            slices: num::nearest_samples(view.focus).clamp(IVec3::ZERO, last),
        }
    }
}

/// How long the previous moment may stay on screen. Longer, and the picture would seem
/// stuck. Somebody who takes the next step within this time is scrubbing.
const HOLD_MS: f64 = 250.0;
/// So long a view that plays waits for the details of a step. Without that, a line that is nearly
/// quick enough brings coarse and sharp pictures in turn. Slower than this would be slow motion,
/// and coarse pictures in time tell more.
const SHARP_MS: f64 = 500.0;
/// Somebody who has not gone on for so long wants to see this slice. Until then the line is left
/// to viewports that show nothing yet, or they would never show anything beside somebody who goes
/// from slice to slice.
const STAY_MS: f64 = 500.0;
/// Moments that are remembered. With more, the picture is far behind anyway.
const MEMORY: usize = 32;

/// Where somebody goes in time and along each axis.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Heading {
    pub(crate) time: Course,
    pub(crate) slices: [Course; 3],
}

/// Where somebody goes along one axis.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Course {
    /// Direction of the last step. 0 before the first one.
    pub(crate) direction: i32,
    /// About how many steps they took in the last [`HOLD_MS`]. If they go on like this, there
    /// will be as many in the next.
    pub(crate) pace: f64,
    /// The same, but it counts as one step however far they went at once.
    changes: f64,
}

impl Course {
    fn go(&mut self, steps: i32, after_ms: f64) {
        let direction = if steps == 0 { self.direction } else { steps.signum() };
        // Somebody who has turned round starts again.
        let before = if direction == self.direction { self.pace } else { 0.0 };
        let left = HOLD_MS / (HOLD_MS + after_ms);
        let pace = before * left + f64::from(steps.unsigned_abs());
        let changes = self.changes * left + f64::from(steps.signum().abs());
        *self = Self { direction, pace, changes };
    }

    /// How long somebody stays at each place if they go on as before, in milliseconds. `None`
    /// before the second step.
    fn beat(self) -> Option<f64> {
        (self.changes > 1.0).then(|| HOLD_MS / (self.changes - 1.0))
    }
}

/// What to draw.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Showing {
    pub(crate) moment: Moment,
    /// When to look again, even if nothing arrives until then.
    pub(crate) wake: Option<f64>,
}

#[derive(Debug)]
pub(crate) struct Timeline {
    shown: Option<Moment>,
    /// What was asked for since then, the newest last.
    asked: VecDeque<Moment>,
    /// The last change, and the end of scrubbing unless it goes on.
    changed_at: f64,
    scrubs_until: f64,
    heading: Heading,
    /// The axes along which the last change went.
    turned: [bool; 3],
    /// The moment that is loaded first,
    pursued: Option<Moment>,
    /// and those before it that are on their way completely.
    coming: Vec<Moment>,
    /// What the view goes through by itself. It waits for each step.
    playing: Option<Playing>,
    /// Whether its last step came without its details.
    is_late: bool,
}

/// How much of what a moment needs is there or on its way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Progress {
    Nothing,
    Some,
    All,
}

impl Default for Timeline {
    fn default() -> Self {
        Self {
            shown: None,
            asked: VecDeque::new(),
            changed_at: f64::NEG_INFINITY,
            scrubs_until: f64::NEG_INFINITY,
            heading: Heading::default(),
            turned: [false; 3],
            pursued: None,
            coming: Vec::new(),
            playing: None,
            is_late: false,
        }
    }
}

impl Timeline {
    /// Who has stopped keeps the direction, but no pace.
    pub(crate) fn heading(&self, now: f64) -> Heading {
        let mut heading = self.heading;
        if now >= self.scrubs_until {
            heading.time.pace = 0.0;
            heading.slices.iter_mut().for_each(|course| course.pace = 0.0);
        }
        heading
    }

    /// Notes what the view goes through by itself.
    pub(crate) fn play(&mut self, playing: Option<Playing>) {
        self.playing = playing;
        self.is_late &= playing.is_some();
    }

    /// Whether the view got from one to the other by itself. Somebody may go through slices while
    /// time plays.
    fn is_played(&self, from: Moment, to: Moment) -> bool {
        let Some(playing) = self.playing else { return false };
        let mut next = from;
        match playing.normal() {
            Some(axis) => next.slices[axis.index()] = to.slices[axis.index()],
            None => next.time = to.time,
        }
        next == to
    }

    /// Notes what is asked for now. Returns whether that is a step which the view took by itself.
    pub(crate) fn ask(&mut self, moment: Moment, now: f64) -> bool {
        let before = self.asked.back().copied();
        if before == Some(moment) {
            return false;
        }
        if let Some(before) = before {
            let after_ms = now - self.changed_at;
            let time = |moment: Moment| num::to_i32(moment.time);
            self.heading.time.go(time(moment) - time(before), after_ms);
            let steps = (moment.slices - before.slices).to_array();
            self.turned = steps.map(|steps| steps != 0);
            for (course, steps) in self.heading.slices.iter_mut().zip(steps) {
                course.go(steps, after_ms);
            }
        }
        // Somebody who goes back and forth does not want to see the detour.
        self.asked.retain(|other| *other != moment);
        if self.asked.len() >= MEMORY {
            // What is on its way will be shown, however fast somebody goes on.
            let is_loading = |m: &Moment| self.pursued == Some(*m) || self.coming.contains(m);
            let oldest = self.asked.iter().position(|moment| !is_loading(moment));
            self.asked.remove(oldest.unwrap_or(0));
        }
        self.asked.push_back(moment);
        // A view that plays waits for each of its steps, so none passes by.
        let is_played = before.is_some_and(|before| self.is_played(before, moment));
        if now < self.changed_at + HOLD_MS && !is_played {
            self.scrubs_until = now + HOLD_MS;
        }
        self.changed_at = now;
        is_played
    }

    /// The moment to load first. `progress` tells how much of a moment has been requested.
    ///
    /// During scrubbing, a moment that has been begun is finished before the next one starts.
    /// Somebody who scrubs faster than data arrives would otherwise never see a complete
    /// picture.
    pub(crate) fn pursue(&mut self, now: f64, progress: impl Fn(Moment) -> Progress) -> Moment {
        let newest = self.asked.back().copied().unwrap_or_default();
        let is_scrubbing = now < self.scrubs_until;
        let is_passing = |m: &Moment| is_scrubbing && *m != newest && Some(*m) != self.shown;
        let pursued = self.pursued.filter(is_passing);
        if let Some(moment) = pursued.filter(|moment| progress(*moment) == Progress::Some) {
            return moment;
        }
        // One that has lost a part, for example for lack of memory, is not worth waiting for.
        // The others are shown when they arrive, unless a newer one is there by then.
        let asked = &self.asked;
        self.coming.extend(pursued);
        self.coming.retain(|moment| {
            is_passing(moment) && asked.contains(moment) && progress(*moment) == Progress::All
        });
        *self.pursued.insert(newest)
    }

    /// Moments that the view has left behind, but that will be shown. All they need is on its
    /// way.
    pub(crate) fn coming(&self) -> &[Moment] {
        &self.coming
    }

    /// The axes across the slices that somebody has gone to and stays at.
    pub(crate) fn sought(&self, now: f64) -> [bool; 3] {
        let stays = self.stays_from().is_some_and(|from| now >= from);
        self.turned.map(|turned| turned && stays)
    }

    /// From when on this is so, if nobody goes on until then. A view that plays goes on by itself.
    pub(crate) fn stays_from(&self) -> Option<f64> {
        let is_there = self.playing.is_none() && self.turned.contains(&true);
        is_there.then_some(self.changed_at + STAY_MS)
    }

    /// How long somebody stays at each slice across an axis, in milliseconds. `None` if they are not
    /// going from one to the next: whoever stays for twice as long has stopped.
    pub(crate) fn beat(&self, axis: Axis, now: f64) -> Option<f64> {
        let i = axis.index();
        let beat = self.heading.slices[i].beat().filter(|_| self.turned[i])?;
        (now < self.changed_at + 2.0 * beat).then_some(beat)
    }

    /// From when on somebody has stopped who goes from one slice to the next.
    pub(crate) fn stops_at(&self, now: f64) -> Option<f64> {
        let beats = Axis::ALL.into_iter().filter_map(|axis| self.beat(axis, now));
        beats.reduce(f64::min).map(|beat| self.changed_at + 2.0 * beat)
    }

    /// When scrubbing ends, unless it goes on.
    pub(crate) fn scrubs_until(&self) -> f64 {
        self.scrubs_until
    }

    /// Whether the last step of a view that plays came without its details.
    pub(crate) fn is_late(&self) -> bool {
        self.is_late
    }

    /// Decides what to draw: the newest moment that `is_whole`. While there is none, what is on
    /// screen stays for a while. After that holes are better than an old picture.
    ///
    /// If the view plays, what is on screen stays until the newest moment has no holes. A step that
    /// the view takes by itself also waits for a while until it `is_sharp`. Once this was not
    /// enough, the steps come without details, until one has them in time again.
    pub(crate) fn show(
        &mut self,
        now: f64,
        is_whole: impl Fn(Moment) -> bool,
        is_sharp: impl Fn(Moment) -> bool,
    ) -> Showing {
        let newest = self.asked.back().copied().unwrap_or_default();
        let shown = self.shown;
        let is_behind = shown.is_some_and(|held| held != newest);
        // Who takes another slice while time plays wants to see it, sharp or not.
        let is_step = is_behind && shown.is_some_and(|held| self.is_played(held, newest));
        let is_sharp = is_step && is_sharp(newest);
        let is_early = is_step && !is_sharp && !self.is_late && now < self.changed_at + SHARP_MS;
        // The one that is held is no progress.
        let is_progress = |moment| if moment == newest { !is_early } else { Some(moment) != shown };
        let arrived =
            self.asked.iter().rposition(|&moment| is_progress(moment) && is_whole(moment));

        let mut wake = is_early.then_some(self.changed_at + SHARP_MS);
        if let Some(place) = arrived {
            self.shown = self.asked.get(place).copied();
            // Whatever was asked for before is history.
            self.asked.drain(..place);
        } else if is_behind && self.playing.is_some() {
            // The one before stays. What arrives leads to a new plan.
        } else if is_behind && now < self.changed_at + HOLD_MS {
            wake = Some(self.changed_at + HOLD_MS);
        } else if shown != Some(newest) {
            self.shown = Some(newest);
            self.asked.retain(|moment| *moment == newest);
        }
        if is_step && self.shown == Some(newest) {
            self.is_late = !is_sharp;
        }
        Showing { moment: self.shown.unwrap_or(newest), wake }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice(z: i32) -> Moment {
        Moment { time: 0, slices: IVec3::new(0, 0, z) }
    }

    /// Shows with these slices in memory.
    fn show(line: &mut Timeline, now: f64, slices: &[i32]) -> (i32, Option<f64>) {
        show_sharp(line, now, slices, slices)
    }

    /// Shows with these slices in memory, and the details of some of them.
    fn show_sharp(
        line: &mut Timeline,
        now: f64,
        slices: &[i32],
        sharp: &[i32],
    ) -> (i32, Option<f64>) {
        let is_among = |slices: &[i32], moment: Moment| slices.contains(&moment.slices.z);
        let Showing { moment, wake } =
            line.show(now, |moment| is_among(slices, moment), |moment| is_among(sharp, moment));
        (moment.slices.z, wake)
    }

    #[test]
    fn the_newest_moment_that_has_arrived_is_shown() {
        let mut line = Timeline::default();
        line.ask(slice(1), 0.0);
        assert_eq!(show(&mut line, 0.0, &[]), (1, None), "holes are better than nothing");
        assert_eq!(show(&mut line, 10.0, &[1]), (1, None));
        for z in 2..10 {
            line.ask(slice(z), f64::from(z) * 20.0);
        }
        assert_eq!(show(&mut line, 190.0, &[1]), (1, Some(430.0)), "for a moment it stays");
        assert_eq!(show(&mut line, 200.0, &[1, 4, 6]).0, 6);
        assert_eq!(show(&mut line, 210.0, &[1, 5, 6]).0, 6, "never back to an older one");
        assert_eq!(show(&mut line, 430.0, &[1, 5, 6]), (9, None), "not for longer");
    }

    #[test]
    fn a_moment_that_has_been_begun_is_finished_first() {
        let mut line = Timeline::default();
        line.ask(slice(0), 0.0);
        let some = |_| Progress::Some;
        line.pursue(0.0, some);
        line.ask(slice(1), 1000.0);
        assert_eq!(line.pursue(1000.0, some), slice(1), "a single step is not scrubbing");
        line.ask(slice(2), 1100.0);
        assert_eq!(line.pursue(1100.0, some), slice(1));
        line.ask(slice(3), 1200.0);
        assert_eq!(line.pursue(1449.0, some), slice(1));
        assert_eq!(line.pursue(1450.0, some), slice(3), "this is what they stopped at");
        line.ask(slice(4), 1460.0);
        assert_eq!(line.pursue(1460.0, |_| Progress::Nothing), slice(4), "nothing was requested");
    }

    /// Nothing would ever be seen otherwise on a line that needs a second for a moment: what is
    /// not wanted any more is cancelled.
    #[test]
    fn a_moment_on_its_way_stays_wanted_until_it_is_shown_or_passed_by() {
        let mut line = Timeline::default();
        let step = |line: &mut Timeline, z: i32, progress: fn(Moment) -> Progress| {
            let now = f64::from(z) * 100.0;
            line.ask(slice(z), now);
            line.pursue(now, progress);
            line.coming().iter().map(|moment| moment.slices.z).collect::<Vec<_>>()
        };
        let all = |_| Progress::All;
        assert_eq!(step(&mut line, 0, all), [0; 0], "this is what is asked for");
        assert_eq!(step(&mut line, 1, all), [0]);
        assert_eq!(step(&mut line, 2, all), [0, 1]);
        assert_eq!(step(&mut line, 3, all), [0, 1, 2]);
        assert_eq!(show(&mut line, 310.0, &[1]).0, 1);
        assert_eq!(step(&mut line, 4, all), [2, 3], "1 is on screen, and 0 is history");
        let lost: fn(Moment) -> Progress =
            |moment| if moment.slices.z == 2 { Progress::Some } else { Progress::All };
        assert_eq!(step(&mut line, 5, lost), [3, 4], "2 will never be complete");
        line.pursue(750.0, all);
        assert_eq!(line.coming(), [], "nobody scrubs any more");
    }

    #[test]
    fn what_is_on_its_way_is_shown_however_fast_somebody_goes_on() {
        let mut line = Timeline::default();
        for z in 0..200 {
            let now = f64::from(z) * 8.0;
            line.ask(slice(z), now);
            // Everything for 5 is on its way, and some of 6.
            line.pursue(now, |moment| match moment.slices.z {
                0..=5 => Progress::All,
                6 => Progress::Some,
                _ => Progress::Nothing,
            });
        }
        assert_eq!(show(&mut line, 1600.0, &[5]).0, 5);
        assert_eq!(show(&mut line, 1700.0, &[5, 6]).0, 6);
    }

    #[test]
    fn a_step_back_does_not_repeat_the_detour() {
        let mut line = Timeline::default();
        for (z, now) in [(5, 0.0), (6, 10.0), (7, 20.0), (5, 30.0)] {
            line.ask(slice(z), now);
            show(&mut line, now, &[5]);
        }
        assert_eq!(show(&mut line, 40.0, &[5, 6, 7]).0, 5);
    }

    #[test]
    fn a_slice_is_sought_once_somebody_stays_there() {
        let mut line = Timeline::default();
        line.ask(slice(1), 0.0);
        assert_eq!((line.sought(900.0), line.stays_from()), ([false; 3], None), "never moved");
        line.ask(slice(2), 1000.0);
        assert_eq!((line.sought(1499.0), line.stays_from()), ([false; 3], Some(1500.0)));
        assert_eq!(line.sought(1500.0), [false, false, true]);
        line.ask(slice(3), 1600.0);
        assert_eq!((line.sought(1700.0), line.stays_from()), ([false; 3], Some(2100.0)));
        line.ask(Moment { time: 1, ..slice(3) }, 3000.0);
        assert_eq!(line.sought(3900.0), [false; 3], "all viewports have a new picture");
    }

    #[test]
    fn no_slice_is_sought_while_a_view_plays() {
        let mut line = playing(1);
        line.ask(slice(2), 1000.0);
        assert_eq!((line.sought(9000.0), line.stays_from()), ([false; 3], None));
        line.play(None);
        assert_eq!(line.sought(9000.0), [false, false, true], "somebody has stopped it here");
    }

    #[test]
    fn the_heading_remembers_every_axis() {
        let mut line = Timeline::default();
        assert_eq!(line.heading(0.0), Heading::default());
        let mut ask = |time, z| line.ask(Moment { time, slices: IVec3::new(3, 3, z) }, 0.0);
        ask(5, 5);
        ask(6, 5);
        ask(6, 4);
        let Heading { time, slices } = line.heading(0.0);
        assert_eq!((time.direction, slices.map(|course| course.direction)), (1, [0, 0, -1]));
    }

    #[test]
    fn the_pace_is_what_somebody_took_in_the_last_quarter_of_a_second() {
        let at = |step: i32| Moment { time: num::to_u32(1000 + step), ..slice(1000 + step) };
        let pace = |line: &Timeline, now: f64| {
            let Heading { time, slices } = line.heading(now);
            assert_eq!(time, slices[2]);
            (time.direction, time.pace)
        };
        for (steps, ms) in [(1, 8.0), (1, 16.0), (-4, 16.0), (1, 100.0)] {
            let mut line = Timeline::default();
            for i in 0..200 {
                line.ask(at(i * steps), f64::from(i) * ms);
            }
            let (now, taken) = (199.0 * ms, f64::from(steps.abs()) * 250.0 / ms);
            let (direction, before) = pace(&line, now);
            assert_eq!(direction, steps.signum());
            assert!((taken..taken * 1.5).contains(&before), "{before} steps, not {taken}");
            assert_eq!(pace(&line, now + 250.0), (direction, 0.0), "stopped");
            line.ask(at(198 * steps), now + ms);
            let steps = f64::from(steps.abs());
            assert_eq!(pace(&line, now + ms), (-direction, steps));
        }
        let mut line = Timeline::default();
        line.ask(at(0), 0.0);
        line.ask(at(300), 1000.0);
        assert_eq!(pace(&line, 1000.0), (1, 0.0), "a jump has none");
    }

    #[test]
    fn whoever_goes_from_slice_to_slice_has_a_beat_until_they_stop() {
        for (steps, ms) in [(1, 16.0), (-3, 100.0), (1, 2000.0)] {
            let mut line = Timeline::default();
            for i in 0..100 {
                line.ask(slice(1000 + i * steps), f64::from(i) * ms);
            }
            let now = 99.0 * ms;
            let beat = line.beat(Axis::Z, now).unwrap();
            assert!((0.99 * ms..1.01 * ms).contains(&beat), "{beat} ms instead of {ms}");
            assert_eq!(line.beat(Axis::X, now), None, "nobody goes there");
            assert_eq!(line.stops_at(now), Some(now + 2.0 * beat));
            let later = now + 2.0 * beat;
            assert_eq!((line.beat(Axis::Z, later), line.stops_at(later)), (None, None));
        }
        let mut line = Timeline::default();
        line.ask(slice(1), 0.0);
        assert_eq!(line.stops_at(0.0), None, "nobody has moved");
        line.ask(slice(9), 1000.0);
        assert_eq!(line.stops_at(1000.0), None, "one jump has no beat");
        line.ask(slice(8), 1500.0);
        assert!(line.beat(Axis::Z, 1500.0).is_some());
        line.ask(Moment { time: 1, ..slice(8) }, 1600.0);
        assert_eq!(line.stops_at(1600.0), None, "all slices are others now");
    }

    /// A view that plays, with this slice on screen.
    fn playing(z: i32) -> Timeline {
        let mut line = Timeline::default();
        line.play(Some(Playing::Z));
        line.ask(slice(z), 0.0);
        assert_eq!(show(&mut line, 0.0, &[z]), (z, None));
        line
    }

    #[test]
    fn whoever_plays_sees_no_holes() {
        let mut line = playing(1);
        line.ask(slice(2), 100.0);
        assert!(line.scrubs_until() < 100.0, "nothing passes by");
        assert_eq!(show(&mut line, 599.0, &[1]), (1, Some(600.0)));
        assert_eq!(show(&mut line, 60_000.0, &[1]), (1, None), "however long it takes");
        assert_eq!(show(&mut line, 60_001.0, &[1, 2]), (2, None));
        line.ask(slice(3), 60_100.0);
        line.play(None);
        assert_eq!(show(&mut line, 60_350.0, &[1, 2]), (3, None), "by hand it stays for a moment");
    }

    #[test]
    fn a_step_waits_for_its_details_but_not_for_long() {
        let mut line = playing(1);
        line.ask(slice(2), 100.0);
        assert_eq!(show_sharp(&mut line, 110.0, &[1, 2], &[1]), (1, Some(600.0)));
        assert_eq!(show_sharp(&mut line, 120.0, &[1, 2], &[1, 2]), (2, None));
        line.ask(slice(3), 200.0);
        line.ask(slice(4), 210.0);
        let both = [1, 2, 3, 4];
        assert_eq!(show_sharp(&mut line, 220.0, &both, &[2]), (3, Some(710.0)), "one before it");
        assert_eq!(show_sharp(&mut line, 709.0, &both, &[2]), (3, Some(710.0)));
        assert_eq!(show_sharp(&mut line, 710.0, &both, &[2]), (4, None));
    }

    #[test]
    fn after_a_late_step_nobody_waits_for_details() {
        let step = |line: &mut Timeline, z, after_ms, sharp: &[i32]| {
            let asked_at = f64::from(z) * 1000.0;
            line.ask(slice(z), asked_at);
            show_sharp(line, asked_at + after_ms, &[1, 2, 3, 4, 5, 6], sharp).0
        };
        let mut line = playing(1);
        assert_eq!(step(&mut line, 2, 500.0, &[]), 2);
        assert_eq!(step(&mut line, 3, 0.0, &[]), 3, "the next would be late, too");
        assert_eq!(step(&mut line, 4, 0.0, &[4]), 4, "this one is in time");
        assert_eq!(step(&mut line, 5, 0.0, &[]), 4);
        assert_eq!(step(&mut line, 5, 500.0, &[]), 5);
        line.play(None);
        line.play(Some(Playing::Z));
        assert_eq!(step(&mut line, 6, 0.0, &[]), 5, "it begins anew");
    }

    #[test]
    fn a_slice_that_somebody_takes_while_time_plays_does_not_wait_for_its_details() {
        let at = |time, z| Moment { time, ..slice(z) };
        let mut line = Timeline::default();
        line.play(Some(Playing::Time));
        line.ask(at(0, 1), 0.0);
        assert_eq!(show(&mut line, 0.0, &[1]), (1, None));
        line.ask(at(0, 2), 1000.0);
        assert_eq!(show(&mut line, 2000.0, &[1]), (1, None), "it would have holes");
        assert_eq!(show_sharp(&mut line, 2010.0, &[1, 2], &[1]), (2, None));
        line.ask(at(1, 2), 3000.0);
        assert_eq!(show_sharp(&mut line, 3010.0, &[1, 2], &[1]), (2, Some(3500.0)), "a step does");
        // The view may take its next step before the slice is there.
        line.ask(at(1, 3), 4000.0);
        line.ask(at(2, 3), 4010.0);
        assert_eq!(show_sharp(&mut line, 4020.0, &[1, 2, 3], &[1]), (3, None));
    }
}
