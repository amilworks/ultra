//! Decides what to fetch and what to decode, so that the chunks that somebody waits for get made.
//!
//! A picture of a video is mostly written as the difference from others. To show one, a decoder has to
//! begin with the last key before it and go through everything in between. So one decoder serves all
//! requests. It goes on from where it is as long as that leads to what is wanted, and begins anew only
//! if it does not. What it passes near the wanted picture is kept, because that is what somebody
//! who plays or steps through a video wants next.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    ops::RangeInclusive,
};

use lens_core::Failure;

use crate::{
    cut::{Cutter, Place},
    film::{Facts, Film, FilmError, Level},
    parts::Parts,
    picture::{Layout, Picture},
};

/// A decoder may keep up to 16 pictures until it gives the first one away, because later ones may
/// belong before it. So it gets some that nobody has asked for.
const DELAY: u32 = 20;
/// If there is no room for so many, it gets this many until it turns out to keep more.
const LEAST_DELAY: u32 = 4;
/// It is not worth beginning anew to leave out so few pictures.
const SKIPPED: u32 = 8;
/// The decoder has something to do as long as so many pictures wait for it, and it is not known to
/// break.
const QUEUE: u32 = 16;
/// It gets pictures that nobody has asked for only if fewer than this wait for it.
const HUNGRY: u32 = 2;
/// So many decoded pictures are copied out of the decoder at the same time. It has few places for them.
const COPIES: usize = 8;
/// A picture that so many later ones have overtaken does not come any more.
const OVERTAKEN: u8 = 16;
/// Parts of the file that are fetched at the same time, and those that are fetched ahead while
/// several time points are wanted.
const FETCHES: usize = 4;
const AHEAD: usize = 4;
/// How far the reader looks ahead at the most, in parts of the file.
const IN_VIEW: usize = 32;
/// The list of the pictures of four days.
const LARGEST_INDEX: u32 = 1 << 27;

/// Something of the video that the server sends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    /// The list of the pictures.
    Index,
    /// The part of the file with this number.
    File(u32),
}

/// What the host does next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// Fetch this. The answer is [`VideoReader::arrived`] or [`VideoReader::failed`].
    Fetch {
        /// What.
        part: Part,
        /// It has no more bytes than this.
        limit: u32,
        /// Whether what a cache has may be no good.
        is_fresh: bool,
    },
    /// Nobody needs this any more. There is no answer.
    Abort(Part),
    /// Begin anew with the decoder. It forgets everything.
    Start {
        /// Whether the hardware has not managed it.
        is_in_software: bool,
    },
    /// Decode a picture. The answer is [`VideoReader::came_out`] with the stamp, some time later.
    Decode {
        /// To tell the pictures apart. They come out in this order.
        stamp: u32,
        /// Whether a decoder can begin with it.
        is_key: bool,
        /// What is in the file.
        coded: Vec<u8>,
    },
    /// Give away everything that is still in the decoder. The answer is [`VideoReader::finished`].
    Finish,
    /// A chunk is there.
    Chunk {
        /// Who has asked for it.
        id: u32,
        /// All its samples.
        samples: Vec<u8>,
    },
    /// A chunk will not come.
    Failed {
        /// Who has asked for it.
        id: u32,
        /// Why.
        failure: Failure,
    },
    /// There is nothing to do until something arrives.
    Idle,
}

#[derive(Clone, Copy, Debug)]
struct Want {
    id: u32,
    place: Place,
}

/// What the decoder does since it began.
#[derive(Debug)]
struct Run {
    /// The key it began with, as a place in the list.
    begin: u32,
    /// Pictures before this time point need others that the decoder has not seen.
    from: u32,
    /// What it gets next.
    next: u32,
    /// The time points that are in it, and how many later ones have come out.
    inside: Vec<(u32, u8)>,
    is_finishing: bool,
}

/// Makes the chunks of one video.
#[derive(Debug)]
pub struct VideoReader {
    cutter: Cutter,
    facts: Facts,
    times: u32,
    film: Option<Film>,
    parts: Parts,
    /// From which place in the list on each part is needed, in this order.
    order: Vec<(u32, u32)>,
    /// Whether the list that came was no good.
    is_list_doubtful: bool,
    fetching: BTreeSet<Part>,
    /// Parts that could not be fetched. Who needs them has been told.
    refused: BTreeSet<u32>,
    /// In the order in which they were asked for.
    wants: VecDeque<Want>,
    /// The time point that was wanted last.
    goal: u32,
    run: Option<Run>,
    /// Time points whose pictures are on their way out of the decoder.
    copying: BTreeSet<u32>,
    pictures: Pictures,
    /// Places in the list at which every decoder breaks.
    bad: BTreeSet<u32>,
    /// It has broken somewhere here. What it had in it is lost, so nobody knows where. The next one gets
    /// these one by one.
    doubtful: RangeInclusive<u32>,
    /// Time points whose pictures are of no use, although the decoder goes on after them.
    damaged: BTreeSet<u32>,
    /// Whether there is a decoder that does without the hardware.
    has_software: bool,
    is_in_software: bool,
    /// Whether the decoder has said nothing for a while.
    is_stalled: bool,
    /// Whether the browser needs the decoder for something else.
    is_resting: bool,
    /// Who waits for a chunk of the first picture that there is, whenever that is.
    trial: Option<u32>,
    /// How many pictures the decoder gets after what is wanted, although there is no room for them.
    delay: u32,
    events: VecDeque<Event>,
}

impl VideoReader {
    /// A reader for an array of so many time points. It keeps decoded pictures in `memory`, in bytes.
    ///
    /// # Errors
    /// If the facts and the levels do not belong together.
    pub fn new(
        facts: Facts,
        levels: &[Level],
        times: u32,
        memory: usize,
        has_software: bool,
    ) -> Result<Self, FilmError> {
        Ok(Self {
            cutter: Cutter::new(&facts, levels)?,
            facts,
            times,
            film: None,
            parts: Parts::new(facts.part_bytes, facts.bytes),
            order: Vec::new(),
            is_list_doubtful: false,
            fetching: BTreeSet::new(),
            refused: BTreeSet::new(),
            wants: VecDeque::new(),
            goal: 0,
            run: None,
            copying: BTreeSet::new(),
            pictures: Pictures { limit: memory, ..Pictures::default() },
            bad: BTreeSet::new(),
            doubtful: RangeInclusive::new(1, 0),
            damaged: BTreeSet::new(),
            has_software,
            is_in_software: false,
            is_stalled: false,
            is_resting: false,
            trial: None,
            delay: LEAST_DELAY,
            events: VecDeque::new(),
        })
    }

    /// Asks for a chunk. If what came last was no good, `is_fresh` makes the reader forget what it
    /// has of the file.
    pub fn read(&mut self, id: u32, place: Place, is_fresh: bool) {
        self.wants.push_back(Want { id, place });
        self.refused.clear();
        if !is_fresh || !self.is_damaged(place.time) {
            return;
        }
        self.damaged.remove(&place.time);
        let Some(film) = &self.film else { return };
        let (Some((key, _)), Some(end)) = (film.begin(place.time), film.place(place.time)) else {
            return;
        };
        self.bad.retain(|bad| !(key..=end).contains(bad));
        for frame in film.frames().get(key as usize..=end as usize).unwrap_or_default() {
            self.parts.of(frame).for_each(|part| self.parts.doubt(part));
        }
    }

    /// Asks for the first chunk of a level at the first time point that has a picture. This tells
    /// whether a decoder makes anything of the video.
    pub fn try_out(&mut self, id: u32, level: u32) {
        self.trial = Some(id);
        self.read(id, Place { level, time: 0, x: 0, y: 0 }, false);
        self.find_first();
    }

    fn find_first(&mut self) {
        let Some(first) = self.film.as_ref().and_then(Film::first) else { return };
        let trial = self.trial.take();
        if let Some(want) = self.wants.iter_mut().find(|want| Some(want.id) == trial) {
            want.place.time = first;
        }
    }

    /// Nobody waits for a chunk any more.
    pub fn cancel(&mut self, id: u32) {
        self.wants.retain(|want| want.id != id);
    }

    /// A part has been fetched.
    pub fn arrived(&mut self, part: Part, bytes: Vec<u8>) {
        if !self.fetching.contains(&part) {
            return;
        }
        match part {
            Part::Index => {
                let film = Film::read(&bytes, self.facts.bytes).ok();
                self.film = film.filter(|film| {
                    film.place(self.times.saturating_sub(1)).is_some()
                        && film.place(self.times).is_none()
                });
                self.is_list_doubtful = self.film.is_none();
                match &self.film {
                    Some(film) => {
                        self.order = film.parts(&self.parts);
                        self.find_first();
                    }
                    None => self.failed(part, Failure::Damaged),
                }
            }
            Part::File(number) if bytes.len() == self.parts.length(number) as usize => {
                let needed = self.fetching.iter().filter_map(|part| match part {
                    Part::File(number) => Some(*number),
                    Part::Index => None,
                });
                let needed = needed.chain(self.in_view()).collect();
                self.parts.put(number, bytes, &needed);
            }
            Part::File(number) => {
                self.parts.doubt(number);
                self.failed(part, Failure::Damaged);
            }
        }
        self.fetching.remove(&part);
    }

    /// A part could not be fetched. Who needs it is told, and may ask again.
    pub fn failed(&mut self, part: Part, failure: Failure) {
        self.fetching.remove(&part);
        let wants = std::mem::take(&mut self.wants);
        for want in wants {
            let needs_it = match part {
                Part::Index => true,
                Part::File(number) => self.needs(want.place.time, number),
            };
            if needs_it {
                self.events.push_back(Event::Failed { id: want.id, failure });
            } else {
                self.wants.push_back(want);
            }
        }
        if let Part::File(number) = part {
            self.refused.insert(number);
        }
    }

    /// Whether a part has to be there before a time point can be shown.
    fn needs(&self, time: u32, part: u32) -> bool {
        let Some(film) = &self.film else { return true };
        let (Some((key, _)), Some(end)) = (film.begin(time), film.last_place(time)) else {
            return true;
        };
        let end = end.saturating_add(DELAY) as usize;
        let frames = film.frames().iter().take(end + 1).skip(key as usize);
        frames.into_iter().any(|frame| self.parts.of(frame).contains(&part))
    }

    /// A picture has come out of the decoder. Returns whether it shall be copied. Then
    /// [`copied`](Self::copied) follows.
    pub fn came_out(&mut self, stamp: u32, width: u32, height: u32) -> bool {
        self.is_stalled = false;
        let Some(run) = &mut self.run else { return false };
        let Some(own) = run.inside.iter().position(|&(time, _)| time == stamp) else {
            return false;
        };
        run.inside.swap_remove(own);
        for (_, later) in run.inside.iter_mut().filter(|(time, _)| *time < stamp) {
            *later += 1;
        }
        let is_whole = stamp >= run.from;
        if run.inside.iter().any(|&(time, later)| later > OVERTAKEN && time >= run.from) {
            self.lose(|later| later > OVERTAKEN);
            if self.run.is_none() {
                return false;
            }
        }
        if !is_whole {
            return false;
        }
        if (width, height) != (self.facts.width, self.facts.height) {
            self.damaged.insert(stamp);
            return false;
        }
        // Those behind the goal are wanted next, whoever plays or goes back. The decoder gets few more
        // than are asked for, so there are never many of the first kind.
        let is_kept =
            stamp > self.goal || self.goal - stamp <= self.room() / 2 || self.is_wanted(stamp);
        let is_new = is_kept && !self.pictures.has(stamp);
        is_new && self.copying.insert(stamp)
    }

    /// The samples of a picture are there, or could not be copied. `is_full` is what the decoder says of
    /// their range, if it says anything: see [`Picture::with_range`].
    pub fn copied(
        &mut self,
        stamp: u32,
        picture: Option<(Layout, Vec<u8>)>,
        is_full: Option<bool>,
    ) {
        if !self.copying.remove(&stamp) {
            return;
        }
        let Facts { width, height, .. } = self.facts;
        let picture =
            picture.and_then(|(layout, samples)| Picture::new(layout, width, height, samples));
        if let Some(picture) = picture {
            let picture = picture.with_range(is_full);
            let needed = self.wants.iter().map(|want| want.place.time).chain(self.soon()).collect();
            self.pictures.put(stamp, picture, &needed);
        } else if !self.fall_back() {
            self.damaged.insert(stamp);
        }
    }

    /// The decoder has given away everything.
    pub fn finished(&mut self) {
        if self.run.as_ref().is_some_and(|run| run.is_finishing) {
            self.lose(|_| true);
            self.run = None;
        }
    }

    /// The decoder has ended with an error.
    pub fn broke(&mut self) {
        let Some(run) = self.run.take() else { return };
        if self.fall_back() {
            return;
        }
        let last = run.next.saturating_sub(1).max(run.begin);
        if self.doubtful.contains(&last) {
            // An earlier one is the reason for what seemed to be wrong with those after it.
            self.bad.retain(|bad| !(last..last + QUEUE).contains(bad));
            self.bad.insert(last);
            return;
        }
        let Some(film) = &self.film else { return };
        let inside = run.inside.iter().filter_map(|&(time, _)| film.place(time)).min();
        let first = inside.unwrap_or(last).min(last);
        // Nothing comes out for those that nobody sees, so nobody knows whether they were fine.
        let before = film.frames().get(run.begin as usize..first as usize).unwrap_or_default();
        let unseen = before.iter().rev().take_while(|frame| frame.time.is_none()).count();
        self.doubtful = first - u32::try_from(unseen).unwrap_or(0)..=last;
    }

    /// The browser has taken the decoder away, and it has nothing to do with the video. None begins
    /// until [`rested`](Self::rested).
    pub fn taken_away(&mut self) {
        self.run = None;
        self.is_resting = true;
    }

    /// The browser may have a decoder again.
    pub const fn rested(&mut self) {
        self.is_resting = false;
    }

    /// The decoder has had nothing to do and has said nothing for a while.
    pub fn stalled(&mut self) {
        self.is_stalled = true;
    }

    /// How many decoded pictures are in memory.
    #[must_use]
    pub fn pictures(&self) -> usize {
        self.pictures.kept.len()
    }

    /// Whether somebody waits for a chunk.
    #[must_use]
    pub fn is_awaited(&self) -> bool {
        !self.wants.is_empty()
    }

    /// Says what to do next. `queue` is how many pictures wait for the decoder.
    pub fn poll(&mut self, queue: u32) -> Event {
        if let Some(event) = self.events.pop_front().or_else(|| self.answer()) {
            return event;
        }
        if self.wants.is_empty() {
            return Event::Idle;
        }
        if self.film.is_none() {
            if self.fetching.insert(Part::Index) {
                let is_fresh = self.is_list_doubtful;
                return Event::Fetch { part: Part::Index, limit: LARGEST_INDEX, is_fresh };
            }
            return Event::Idle;
        }
        if self.is_resting || self.run.as_ref().is_some_and(|run| run.is_finishing) {
            return Event::Idle;
        }
        if let Some(begin) = self.beginning() {
            return begin;
        }
        if let Some(event) = self.fetch() {
            return event;
        }
        self.feed(queue)
    }

    /// A chunk that can be made, or never will be.
    fn answer(&mut self) -> Option<Event> {
        let ready = self.wants.iter().position(|&Want { place, .. }| {
            self.pictures.has(place.time) || !self.cutter.has(place) || self.is_damaged(place.time)
        })?;
        let Want { id, place } = self.wants.remove(ready)?;
        self.goal = place.time;
        let samples = self.pictures.get(place.time);
        let samples = samples.and_then(|picture| self.cutter.cut(picture, place));
        Some(match samples {
            Some(samples) => Event::Chunk { id, samples },
            None => Event::Failed { id, failure: Failure::Damaged },
        })
    }

    /// Whether there is no hope for a time point.
    fn is_damaged(&self, time: u32) -> bool {
        if time >= self.times || self.damaged.contains(&time) {
            return true;
        }
        let Some(film) = &self.film else { return false };
        match (film.begin(time), film.place(time)) {
            (Some((key, _)), Some(place)) => self.bad.range(key..=place).next().is_some(),
            _ => true,
        }
    }

    fn is_wanted(&self, time: u32) -> bool {
        self.wants.iter().any(|want| want.place.time == time)
    }

    /// The first time point that is not on its way out of the decoder.
    fn next_goal(&self) -> Option<u32> {
        let mut times = self.wants.iter().map(|want| want.place.time);
        times.find(|time| !self.copying.contains(time))
    }

    /// Begins anew if what is wanted next lies behind, or far ahead.
    fn beginning(&mut self) -> Option<Event> {
        let time = self.next_goal()?;
        self.goal = time;
        if self.run.as_ref().is_some_and(|run| self.is_ahead(run, time)) {
            return None;
        }
        let (begin, from) = self.film.as_ref()?.begin(time)?;
        self.run = Some(Run { begin, from, next: begin, inside: Vec::new(), is_finishing: false });
        self.is_stalled = false;
        Some(Event::Start { is_in_software: self.is_in_software })
    }

    /// Whether the decoder gets to a time point by going on, and not much later than by beginning
    /// anew.
    fn is_ahead(&self, run: &Run, time: u32) -> bool {
        let Some(film) = &self.film else { return false };
        if time < run.from {
            return false;
        }
        if run.inside.iter().any(|&(inside, _)| inside == time) {
            return true;
        }
        let (Some(place), Some((key, _))) = (film.place(time), film.begin(time)) else {
            return false;
        };
        place >= run.next && key <= run.next.saturating_add(SKIPPED) && self.is_free(run.next, key)
    }

    /// Whether a decoder gets from one place to a later one. A picture in between may break it, or not be
    /// there. Nobody has asked for that one.
    fn is_free(&self, from: u32, to: u32) -> bool {
        let Some(film) = &self.film else { return false };
        let between = from..to.max(from);
        let is_there = |place| {
            let frame = film.frames().get(place as usize);
            frame.is_none_or(|frame| self.parts.of(frame).all(|part| !self.refused.contains(&part)))
        };
        self.bad.range(between.clone()).next().is_none()
            && (self.refused.is_empty() || between.into_iter().all(is_there))
    }

    /// From which place on nobody has asked for a picture, and from which place on the decoder gets
    /// none, however much room there is.
    fn limits(&self) -> (u32, u32) {
        let (Some(film), Some(run)) = (&self.film, &self.run) else { return (0, 0) };
        let mut end = 0;
        for want in &self.wants {
            let time = want.place.time;
            let (Some(last), Some((key, _))) = (film.last_place(time), film.begin(time)) else {
                continue;
            };
            if time >= run.from && key <= end.max(run.next).saturating_add(SKIPPED) {
                end = end.max(last + 1);
            }
        }
        let bad = self.bad.range(run.next..).next().copied().unwrap_or(u32::MAX);
        let last = u32::try_from(film.frames().len()).unwrap_or(u32::MAX);
        (end, end.saturating_add(DELAY).min(last).min(bad))
    }

    /// The parts that the decoder needs next, in this order. Those that could not be fetched are left
    /// out until somebody asks again.
    fn in_view(&self) -> Vec<u32> {
        let (Some(film), Some(run)) = (&self.film, &self.run) else { return Vec::new() };
        let limit = self.limits().1;
        // Whoever wants one time point after the other will go on.
        let first = self.wants.front().map(|want| want.place.time);
        let goes_on = self.wants.iter().any(|want| Some(want.place.time) != first);
        let next = film.frames().get(run.next as usize);
        let next = next.into_iter().flat_map(|frame| self.parts.of(frame));
        let after = self.order.partition_point(|&(place, _)| place <= run.next);
        let later = self.order.get(after..).unwrap_or_default().iter().copied();
        let mut parts = Vec::new();
        let mut ahead = 0;
        for (place, part) in next.map(|part| (run.next, part)).chain(later) {
            if parts.contains(&part) || self.refused.contains(&part) {
                continue;
            }
            if place >= limit {
                if !goes_on || ahead == AHEAD {
                    break;
                }
                ahead += 1;
            }
            parts.push(part);
            if parts.len() == IN_VIEW {
                break;
            }
        }
        parts
    }

    fn fetch(&mut self) -> Option<Event> {
        let needed = self.in_view();
        let useless = self
            .fetching
            .iter()
            .find(|part| matches!(part, Part::File(number) if !needed.contains(number)));
        if let Some(&part) = useless {
            self.fetching.remove(&part);
            return Some(Event::Abort(part));
        }
        if self.fetching.len() >= FETCHES {
            return None;
        }
        let missing = needed.into_iter().find(|&number| {
            !self.parts.has(number) && !self.fetching.contains(&Part::File(number))
        })?;
        let part = Part::File(missing);
        self.fetching.insert(part);
        let is_fresh = self.parts.is_doubtful(missing);
        Some(Event::Fetch { part, limit: self.parts.length(missing), is_fresh })
    }

    fn feed(&mut self, queue: u32) -> Event {
        let (asked, end) = self.limits();
        let is_held_back = self.holds_back();
        let room = self.room() as usize;
        let limit = if self.taken() < room {
            end
        } else {
            asked.saturating_add(if is_held_back { self.delay } else { 0 }).min(end)
        };
        let (Some(film), Some(run)) = (&self.film, &mut self.run) else { return Event::Idle };
        let frame = film.frames().get(run.next as usize).filter(|_| run.next < limit);
        let Some(frame) = frame else {
            // Everything is in the decoder that may go in. It holds some back until it knows that
            // no others come.
            let is_end = film.frames().len() == run.next as usize || self.bad.contains(&run.next);
            if !is_held_back || !self.copying.is_empty() || !(is_end || self.is_stalled) {
                return Event::Idle;
            }
            if run.next < end {
                // It keeps more of them than there is room for, and gets them all the same.
                self.delay = self.delay.max(run.next.saturating_sub(asked)).saturating_mul(2);
                self.is_stalled = false;
                return self.feed(queue);
            }
            run.is_finishing = true;
            return Event::Finish;
        };
        let most = if self.doubtful.contains(&run.next) {
            1
        } else if run.next < asked {
            QUEUE
        } else {
            HUNGRY
        };
        if queue >= most || self.copying.len() >= COPIES.min(room.max(1)) {
            return Event::Idle;
        }
        let Some(coded) = self.parts.read(frame) else { return Event::Idle };
        // Those that nobody sees have stamps, too, and nothing comes out for them.
        let stamp = frame.time.unwrap_or_else(|| self.times.saturating_add(run.next));
        run.next += 1;
        run.inside.extend(frame.time.map(|time| (time, 0)));
        self.is_stalled = false;
        Event::Decode { stamp, is_key: frame.is_key, coded }
    }

    /// Whether the decoder has a picture in it that somebody waits for.
    fn holds_back(&self) -> bool {
        let inside = self.run.iter().flat_map(|run| &run.inside);
        inside.into_iter().any(|&(time, _)| self.is_wanted(time))
    }

    /// The time points that somebody may want next. Whoever has asked for a part of the picture at the
    /// goal may ask for the rest of it a moment later, and the others are for those who play.
    const fn soon(&self) -> RangeInclusive<u32> {
        self.goal..=self.goal.saturating_add(DELAY)
    }

    /// How many pictures there are or will be that somebody may want next.
    fn taken(&self) -> usize {
        let inside = self.run.as_ref().map_or(0, |run| run.inside.len());
        self.pictures.kept.range(self.soon()).count() + self.copying.len() + inside
    }

    /// How many pictures there is room for.
    fn room(&self) -> u32 {
        let picture = Layout::I420.bytes(self.facts.width, self.facts.height).max(1);
        u32::try_from(self.pictures.limit / picture).unwrap_or(u32::MAX)
    }

    /// Some pictures that are in the decoder will not come out.
    fn lose(&mut self, is_lost: impl Fn(u8) -> bool) {
        let Some(run) = &mut self.run else { return };
        let from = run.from;
        let lost: Vec<_> = run.inside.extract_if(.., |(_, later)| is_lost(*later)).collect();
        let mut lost =
            lost.into_iter().map(|(time, _)| time).filter(|&time| time >= from).peekable();
        if lost.peek().is_some() && !self.fall_back() {
            self.damaged.extend(lost);
        }
    }

    /// Goes on without the hardware, if that has not been tried yet.
    fn fall_back(&mut self) -> bool {
        let is_possible = self.has_software && !self.is_in_software;
        if is_possible {
            self.is_in_software = true;
            self.run = None;
        }
        is_possible
    }
}

/// Decoded pictures by their time points.
#[derive(Debug, Default)]
struct Pictures {
    kept: BTreeMap<u32, (Picture, u64)>,
    bytes: usize,
    limit: usize,
    uses: u64,
}

impl Pictures {
    fn has(&self, time: u32) -> bool {
        self.kept.contains_key(&time)
    }

    fn get(&mut self, time: u32) -> Option<&Picture> {
        self.uses += 1;
        let (picture, used) = self.kept.get_mut(&time)?;
        *used = self.uses;
        Some(picture)
    }

    /// Those that nobody has used for the longest time go, but none that somebody waits for.
    fn put(&mut self, time: u32, picture: Picture, wanted: &BTreeSet<u32>) {
        self.uses += 1;
        self.bytes += picture.bytes();
        if let Some((before, _)) = self.kept.insert(time, (picture, self.uses)) {
            self.bytes -= before.bytes();
        }
        while self.bytes > self.limit {
            let free = self.kept.iter().filter(|(other, _)| !wanted.contains(other));
            let Some((&oldest, _)) = free.min_by_key(|(_, (_, used))| *used) else { return };
            if let Some((gone, _)) = self.kept.remove(&oldest) {
                self.bytes -= gone.bytes();
            }
        }
    }
}
