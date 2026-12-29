//! Whole sessions with a server and a decoder that are not real.
//!
//! The coded pictures say which place they have in the list, and the decoder knows which others it must
//! have seen before. What it gives away is grey, and how grey says which time point it is.

#![expect(clippy::unwrap_used, clippy::panic, reason = "this is test code")]

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use lens_core::Failure;
use lens_video::{Coding, Event, Facts, Layout, Level, Part, Place, VideoReader};
use proptest::prelude::*;

const WIDTH: u32 = 8;
const HEIGHT: u32 = 6;
/// Of a coded picture, and of a part of the file. Neither fits into the other.
const CODED: u32 = 10;
const PART: u32 = 64;

/// How a video is written: groups of pictures that begin with a key.
#[derive(Clone, Debug)]
struct Video {
    /// For each picture in the order of decoding: its time point and whether it is a key.
    pictures: Vec<(Option<u32>, bool)>,
}

impl Video {
    /// Groups of these sizes. In each of them, `between` pictures come after the one that follows them.
    /// If a group is open, those before its key are written after it. After each `hidden`-th picture
    /// there is one that nobody sees.
    fn new(groups: &[u32], between: u32, is_open: bool, hidden: u32) -> Self {
        let mut pictures: Vec<(Option<u32>, bool)> = Vec::new();
        let mut time = 0;
        for (number, &size) in groups.iter().enumerate() {
            let end = time + size;
            let mut is_key = true;
            // The first group has nothing before its key.
            if number > 0 && is_open {
                let key = (time + between).min(end - 1);
                pictures.push((Some(key), true));
                pictures.extend((time..key).map(|time| (Some(time), false)));
                (time, is_key) = (key + 1, false);
            }
            while time < end {
                let next = if is_key { time } else { (time + between).min(end - 1) };
                pictures.push((Some(next), is_key));
                pictures.extend((time..next).map(|time| (Some(time), false)));
                (time, is_key) = (next + 1, false);
                if hidden > 0 && time % hidden == 0 {
                    pictures.push((None, false));
                }
            }
        }
        Self { pictures }
    }

    /// The same without what is before a time point. Whoever cuts a video without coding it again
    /// keeps the pictures that the others need, and hides them.
    fn cut(mut self, from: u32) -> Self {
        for (time, _) in &mut self.pictures {
            *time = time.and_then(|time| time.checked_sub(from));
        }
        self
    }

    fn times(&self) -> u32 {
        u32::try_from(self.pictures.iter().filter(|(time, _)| time.is_some()).count()).unwrap()
    }

    fn list(&self) -> Vec<u8> {
        let entry = |(place, &(time, is_key)): (u64, &(Option<u32>, bool))| {
            let size = CODED | u32::from(is_key) << 31;
            let time = time.unwrap_or(u32::MAX);
            [
                &(u64::from(CODED) * place).to_le_bytes()[..],
                &size.to_le_bytes(),
                &time.to_le_bytes(),
            ]
            .concat()
        };
        (0..).zip(&self.pictures).flat_map(entry).collect()
    }

    fn file(&self) -> Vec<u8> {
        let count = u32::try_from(self.pictures.len()).unwrap();
        (0..count).flat_map(|place| [place.to_le_bytes(); 3].concat()[..10].to_vec()).collect()
    }
}

/// What is known about the greys: one for each time point.
fn grey(time: u32) -> u8 {
    u8::try_from(time % 251).unwrap()
}

/// A decoder like those in browsers.
#[derive(Debug, Default)]
struct Decoder {
    /// It keeps so many pictures back.
    delay: usize,
    /// The place of the last picture. `None` if it wants a key.
    last: Option<u32>,
    /// The time point of the key that it began with.
    from: u32,
    inside: BTreeSet<u32>,
    queue: VecDeque<(u32, bool, Vec<u8>)>,
    out: VecDeque<u32>,
    is_finishing: bool,
    /// How often it began.
    starts: usize,
    decoded: usize,
}

/// How things go wrong.
#[derive(Clone, Debug, Default)]
struct Trouble {
    /// The decoder ends with an error at this place in the list.
    breaks: Option<u32>,
    /// Only the hardware does.
    is_hardware: bool,
    /// The decoder says nothing about this time point.
    swallows: Option<u32>,
    /// The server fails to send this part, so many times.
    fails: Option<(u32, u32)>,
}

struct Session {
    video: Video,
    file: Vec<u8>,
    reader: VideoReader,
    decoder: Decoder,
    trouble: Trouble,
    is_in_software: bool,
    fetching: Vec<Part>,
    copying: Vec<u32>,
    answers: BTreeMap<u32, Result<u8, Failure>>,
    fetched: usize,
    copied: usize,
}

/// What happens next is chosen from what can happen.
type Choices<'a> = &'a mut dyn FnMut(usize) -> usize;

impl Session {
    fn new(video: Video, delay: usize, room: usize, trouble: Trouble) -> Self {
        let file = video.file();
        let facts = Facts {
            width: WIDTH,
            height: HEIGHT,
            turned: 0,
            coding: Coding { red: 0.299, blue: 0.114, is_full: true },
            part_bytes: PART,
            bytes: file.len() as u64,
        };
        let level = Level { width: WIDTH, height: HEIGHT, chunk_width: 4, chunk_height: HEIGHT };
        let memory = room * Layout::I420.bytes(WIDTH, HEIGHT);
        let has_software = trouble.is_hardware;
        let reader =
            VideoReader::new(facts, &[level], video.times(), memory, has_software).unwrap();
        Self {
            video,
            file,
            reader,
            decoder: Decoder { delay, ..Decoder::default() },
            trouble,
            is_in_software: false,
            fetching: Vec::new(),
            copying: Vec::new(),
            answers: BTreeMap::new(),
            fetched: 0,
            copied: 0,
        }
    }

    /// Each time point has two chunks.
    fn ask(&mut self, id: u32, time: u32) {
        self.reader.read(id, Place { level: 0, time, x: id % 2, y: 0 }, false);
    }

    /// Does what the reader says until it has nothing to say.
    fn obey(&mut self) {
        for _ in 0..100_000 {
            let queue = u32::try_from(self.decoder.queue.len()).unwrap();
            match self.reader.poll(queue) {
                Event::Idle => return,
                Event::Fetch { part, limit, .. } => {
                    assert!(!self.fetching.contains(&part), "{part:?} is asked for twice");
                    if let Part::File(number) = part {
                        let rest = self.file.len() - (number * PART) as usize;
                        assert_eq!(limit as usize, rest.min(PART as usize));
                    }
                    self.fetching.push(part);
                }
                Event::Abort(part) => self.fetching.retain(|&other| other != part),
                Event::Start { is_in_software } => {
                    self.is_in_software = is_in_software;
                    let Decoder { delay, starts, decoded, .. } = self.decoder;
                    self.decoder =
                        Decoder { delay, decoded, starts: starts + 1, ..Decoder::default() };
                }
                Event::Decode { stamp, is_key, coded } => {
                    assert!(!self.decoder.is_finishing);
                    self.decoder.queue.push_back((stamp, is_key, coded));
                }
                Event::Finish => self.decoder.is_finishing = true,
                Event::Chunk { id, samples } => {
                    let first = samples[0];
                    assert!(samples.iter().all(|&sample| sample == first));
                    assert_eq!(samples.len(), 3 * 4 * 6);
                    assert_eq!(self.answers.insert(id, Ok(first)), None, "two answers");
                }
                Event::Failed { id, failure } => {
                    assert_eq!(self.answers.insert(id, Err(failure)), None, "two answers");
                }
            }
        }
        panic!("the reader never comes to rest");
    }

    /// One thing happens. Returns whether anything could.
    fn go_on(&mut self, choose: Choices<'_>) -> bool {
        // What is done is told at once, and the line is the slowest.
        let can = [
            !self.copying.is_empty(),
            !self.decoder.out.is_empty(),
            !self.decoder.queue.is_empty(),
            !self.fetching.is_empty(),
            self.decoder.is_finishing
                && self.decoder.queue.is_empty()
                && self.decoder.out.is_empty(),
        ];
        let possible: Vec<_> = (0..can.len()).filter(|&what| can[what]).collect();
        if possible.is_empty() {
            if !self.reader.is_awaited() {
                return false;
            }
            // The timer of the host.
            self.reader.stalled();
            self.obey();
            let has_more = self.decoder.is_finishing || !self.decoder.queue.is_empty();
            return has_more || !self.reader.is_awaited();
        }
        match possible[choose(possible.len())] {
            3 => self.arrive(choose),
            2 => self.decode(),
            1 => {
                let time = self.decoder.out.pop_front().unwrap();
                if self.reader.came_out(time, WIDTH, HEIGHT) {
                    self.copying.push(time);
                }
            }
            0 => {
                let time = self.copying.swap_remove(choose(self.copying.len()));
                let mut samples = vec![128; Layout::I420.bytes(WIDTH, HEIGHT)];
                samples[..(WIDTH * HEIGHT) as usize].fill(grey(time));
                self.copied += 1;
                self.reader.copied(time, Some((Layout::I420, samples)), None);
            }
            _ => {
                self.decoder.is_finishing = false;
                self.decoder.last = None;
                self.reader.finished();
            }
        }
        self.obey();
        true
    }

    fn arrive(&mut self, choose: Choices<'_>) {
        let part = self.fetching.swap_remove(choose(self.fetching.len()));
        self.fetched += 1;
        match (part, &mut self.trouble.fails) {
            (Part::File(number), Some((fails, times))) if number == *fails && *times > 0 => {
                *times -= 1;
                self.reader.failed(part, Failure::Server);
            }
            (Part::Index, _) => self.reader.arrived(part, self.video.list()),
            (Part::File(number), _) => {
                let rest = &self.file[(number * PART) as usize..];
                let bytes = rest[..rest.len().min(PART as usize)].to_vec();
                self.reader.arrived(part, bytes);
            }
        }
    }

    /// The decoder takes a picture. It checks that it has all others that this one needs.
    fn decode(&mut self) {
        let decoder = &mut self.decoder;
        let (stamp, is_key, coded) = decoder.queue.pop_front().unwrap();
        let place = u32::from_le_bytes(*coded.first_chunk().unwrap());
        let (time, key) = self.video.pictures[place as usize];
        assert_eq!((coded.len(), is_key), (CODED as usize, key));
        assert_eq!(stamp, time.unwrap_or(self.video.times() + place));
        let is_next = decoder.last.is_some_and(|last| last + 1 == place);
        assert!(is_next || is_key && decoder.last.is_none(), "{place} after {:?}", decoder.last);
        if decoder.last.is_none() {
            decoder.from = time.unwrap_or(0);
        }
        decoder.last = Some(place);
        decoder.decoded += 1;
        let is_broken = self.trouble.breaks == Some(place);
        if is_broken && !(self.trouble.is_hardware && self.is_in_software) {
            decoder.queue.clear();
            decoder.out.clear();
            decoder.inside.clear();
            decoder.is_finishing = false;
            self.reader.broke();
            return;
        }
        // Pictures that need others from before the first key are left out, as decoders do.
        let is_shown = time.filter(|&time| time >= decoder.from);
        decoder.inside.extend(is_shown.filter(|&time| self.trouble.swallows != Some(time)));
        self.give(decoder_delay(&self.decoder));
    }

    fn give(&mut self, kept: usize) {
        while self.decoder.inside.len() > kept {
            self.decoder.out.extend(self.decoder.inside.pop_first());
        }
    }

    /// One thing happens, and a decoder that has nothing more to come gives everything away.
    fn step(&mut self, choose: Choices<'_>) -> bool {
        if self.decoder.is_finishing && self.decoder.queue.is_empty() {
            self.give(0);
        }
        self.go_on(choose)
    }

    /// Goes on until nothing happens any more.
    fn rest(&mut self, choose: Choices<'_>) {
        self.obey();
        for _ in 0..20_000 {
            if !self.step(choose) {
                assert!(!self.reader.is_awaited(), "somebody waits for ever: {:?}", self.decoder);
                return;
            }
        }
        panic!("it never ends");
    }
}

const fn decoder_delay(decoder: &Decoder) -> usize {
    decoder.delay
}

/// Always the first of what can happen.
fn in_order(_: usize) -> usize {
    0
}

fn play(session: &mut Session, times: impl IntoIterator<Item = u32>) {
    // A few time points are always asked for ahead.
    let times: Vec<_> = times.into_iter().collect();
    for (id, &time) in (0..).zip(&times) {
        session.ask(id, time);
        if id >= 5 {
            session.obey();
            while !session.answers.contains_key(&(id - 5)) {
                assert!(session.step(&mut in_order));
            }
        }
    }
    session.rest(&mut in_order);
    for (id, &time) in (0..).zip(&times) {
        assert_eq!(session.answers[&id], Ok(grey(time)), "{time}");
    }
}

#[test]
fn who_plays_a_video_decodes_every_picture_once() {
    for (between, is_open, delay) in [(0, false, 0), (2, false, 3), (2, true, 12), (3, true, 16)] {
        let video = Video::new(&[30, 30, 30], between, is_open, 0);
        let mut session = Session::new(video, delay, 40, Trouble::default());
        play(&mut session, 0..90);
        assert_eq!((session.decoder.starts, session.decoder.decoded), (1, 90), "{delay}");
        assert_eq!(session.fetched, 1 + 900_usize.div_ceil(PART as usize));
    }
}

/// Not all chunks of a picture are asked for at the same time: the renderer asks for as much as it
/// may, in this order, and that may end in the middle of a picture.
#[test]
fn a_picture_stays_for_who_asks_for_the_rest_of_it_a_little_later() {
    let mut session = Session::new(Video::new(&[90], 2, false, 0), 3, 8, Trouble::default());
    for time in 0..80 {
        session.ask(2 * (time + 1), time + 1);
        session.ask(2 * time + 1, time);
        session.rest(&mut in_order);
        assert_eq!(session.answers[&(2 * time + 1)], Ok(grey(time)));
    }
    assert_eq!(session.decoder.starts, 1);
}

/// A picture that is large for the memory of a phone, and has many chunks. Only so many of them are asked
/// for at a time, and the next ones a moment after an answer. Two pictures have room.
#[test]
fn a_phone_decodes_every_picture_of_a_large_video_once() {
    const CHUNKS: u32 = 12;
    const SHOWN: u32 = 100;
    const AHEAD: u32 = 10;
    for (delay, jobs, pause) in [(0, 4, 2), (0, 8, 6), (2, 4, 6), (4, 8, 2), (9, 8, 2)] {
        let mut session =
            Session::new(Video::new(&[250], 0, false, 0), delay, 2, Trouble::default());
        let (mut asked, mut waits, mut most) = (0, 0, 0);
        let mut turn = 0;
        let mut choose = |count: usize| {
            turn += 7;
            turn % count
        };
        while session.answers.len() < (CHUNKS * SHOWN) as usize {
            let done = u32::try_from(session.answers.len()).unwrap();
            if waits == 0 {
                let end = (done + jobs).min((done / CHUNKS + AHEAD) * CHUNKS).min(CHUNKS * SHOWN);
                for id in asked..end {
                    session.ask(id, id / CHUNKS);
                }
                asked = asked.max(end);
                waits = pause;
            } else {
                waits -= 1;
            }
            session.obey();
            session.step(&mut choose);
            most = most.max(session.reader.pictures());
        }
        let Decoder { starts, decoded, .. } = session.decoder;
        assert_eq!(starts, 1, "{delay} are held back");
        assert!(decoded <= SHOWN as usize + 20, "{decoded} for {SHOWN}");
        // Those on their way out of the decoder cannot be stopped.
        assert!(most <= 8, "{most} pictures were kept with {delay} held back");
    }
}

/// A decoder may keep back more than there is room for. It gets as many as it takes to say something.
#[test]
fn a_decoder_that_holds_back_many_gets_them_without_room() {
    for delay in 0..=16 {
        let mut session =
            Session::new(Video::new(&[90], 0, false, 0), delay, 1, Trouble::default());
        for time in 0..60 {
            session.ask(time, time);
            session.rest(&mut in_order);
            assert_eq!(session.answers[&time], Ok(grey(time)));
        }
        assert_eq!(session.decoder.starts, 1, "{delay}");
    }
}

/// What is known of a part that never comes: nobody waits for it for ever, and nobody asks for it again and
/// again.
#[test]
fn a_part_that_never_comes_is_not_asked_for_without_end() {
    let mut last = 0;
    for part in 1..12 {
        for (first, then) in
            (0..60).flat_map(|first| (0..60).step_by(3).map(move |then| (first, then)))
        {
            let trouble = Trouble { fails: Some((part, u32::MAX)), ..Trouble::default() };
            let mut session = Session::new(Video::new(&[4, 20, 6, 30], 0, false, 0), 0, 4, trouble);
            session.ask(0, first);
            session.rest(&mut in_order);
            session.ask(1, then);
            session.ask(2, (then + 7) % 60);
            session.rest(&mut in_order);
            assert!(session.fetched < 30, "{} fetches for {first} and {then}", session.fetched);
            last = last.max(session.fetched);
        }
    }
    assert!(last > 5);
}

/// The decoder is just before the place where it breaks, and somebody asks for what is behind it.
#[test]
fn a_leap_over_a_damaged_picture_ends_behind_it() {
    for bad in [12, 15, 18, 19] {
        for (delay, room) in [(0, 1), (0, 2), (2, 2), (3, 8)] {
            for (second, third) in
                (0..bad).flat_map(|time| (1..5).map(move |back| (time, bad - back)))
            {
                let trouble = Trouble { breaks: Some(bad), ..Trouble::default() };
                let mut session =
                    Session::new(Video::new(&[20, 20, 20], 0, false, 0), delay, room, trouble);
                let mut turn = 0;
                let mut choose = |count: usize| {
                    turn += 1;
                    turn % count
                };
                for (id, time) in (0..).zip([bad, second, third, 25]) {
                    session.ask(id, time);
                    session.rest(&mut choose);
                }
                assert_eq!(session.answers[&3], Ok(grey(25)), "{bad}, {second}, {third}");
            }
        }
    }
}

/// What comes before the first key of a recording cannot be shown. That does not tell anything about the
/// rest of it.
#[test]
fn a_video_is_tried_out_with_the_first_picture_that_there_is() {
    for (hidden, is_open) in [(0, false), (0, true), (3, false), (3, true)] {
        let mut video = Video::new(&[6, 6], 2, is_open, hidden);
        video.pictures[0].1 = false;
        let mut session = Session::new(video, 2, 4, Trouble::default());
        session.reader.try_out(7, 0);
        session.rest(&mut in_order);
        // Those that are written after the key and shown before it need the ones before the cut.
        let first = if is_open { 8 } else { 6 };
        assert_eq!(session.answers[&7], Ok(grey(first)), "{hidden} are hidden");
        // Once the list is there it is known at once.
        session.reader.try_out(8, 0);
        session.rest(&mut in_order);
        assert_eq!(session.answers[&8], Ok(grey(first)));
    }
}

/// Nothing ever comes out for the picture that breaks the decoder.
#[test]
fn a_hidden_key_that_breaks_every_decoder_is_not_tried_for_ever() {
    let trouble = Trouble { breaks: Some(0), ..Trouble::default() };
    let mut session = Session::new(Video::new(&[11, 5], 0, false, 0).cut(4), 0, 8, trouble);
    session.ask(0, 2);
    session.ask(1, 8);
    session.rest(&mut in_order);
    let answers: Vec<_> = session.answers.values().copied().collect();
    assert_eq!(answers, [Err(Failure::Damaged), Ok(grey(8))]);
    assert!(session.decoder.starts < 6, "{} starts", session.decoder.starts);
}

/// Such a file often begins with a hidden key and with pictures that are shown in another order than they
/// are written.
#[test]
fn a_video_that_was_cut_shows_every_picture() {
    for (cut, is_open) in (0..25).flat_map(|cut| [(cut, false), (cut, true)]) {
        let video = Video::new(&[12, 12, 12], 3, is_open, 5).cut(cut);
        let times = video.times();
        let mut session = Session::new(video, 3, 8, Trouble::default());
        for time in 0..times {
            session.ask(time, time);
            session.rest(&mut in_order);
            assert_eq!(session.answers[&time], Ok(grey(time)), "{time} after {cut}");
        }
        assert_eq!(session.decoder.starts, 1);
    }
}

/// A list that came damaged is damaged in the cache of the browser, too.
#[test]
fn a_damaged_list_is_fetched_past_all_caches() {
    let mut session = Session::new(Video::new(&[5], 0, false, 0), 0, 10, Trouble::default());
    let mut asked = Vec::new();
    for (id, list) in [(0, vec![1; 15]), (1, session.video.list())] {
        session.ask(id, 0);
        while let event = session.reader.poll(0)
            && event != Event::Idle
        {
            if let Event::Fetch { part: Part::Index, is_fresh, .. } = event {
                asked.push(is_fresh);
                session.reader.arrived(Part::Index, list.clone());
            }
        }
    }
    assert_eq!(asked, [false, true]);
}

/// Recordings of screens have hours of small pictures after a single key, and thousands of them lie in
/// one part of the file.
#[test]
#[expect(clippy::disallowed_methods, reason = "this test does not run in a browser")]
fn a_leap_in_a_long_recording_is_worked_out_in_no_time() {
    const COUNT: u32 = 90_000;
    const SMALL: u32 = 100;
    let entry = |time: u32| {
        let size = SMALL | u32::from(time == 0) << 31;
        let offset = u64::from(SMALL) * u64::from(time);
        [&offset.to_le_bytes()[..], &size.to_le_bytes(), &time.to_le_bytes()].concat()
    };
    let list: Vec<_> = (0..COUNT).flat_map(entry).collect();
    let facts = Facts {
        width: WIDTH,
        height: HEIGHT,
        turned: 0,
        coding: Coding { red: 0.299, blue: 0.114, is_full: true },
        part_bytes: 256 << 10,
        bytes: u64::from(SMALL * COUNT),
    };
    let level = Level { width: WIDTH, height: HEIGHT, chunk_width: 4, chunk_height: HEIGHT };
    let mut reader = VideoReader::new(facts, &[level], COUNT, 1 << 20, false).unwrap();
    reader.read(0, Place { level: 0, time: COUNT - 1, x: 0, y: 0 }, false);
    let begun = std::time::Instant::now();
    loop {
        match reader.poll(0) {
            Event::Fetch { part: Part::Index, .. } => reader.arrived(Part::Index, list.clone()),
            Event::Fetch { part, limit, .. } => reader.arrived(part, vec![0; limit as usize]),
            Event::Decode { stamp, .. } => {
                if reader.came_out(stamp, WIDTH, HEIGHT) {
                    let samples = vec![128; Layout::I420.bytes(WIDTH, HEIGHT)];
                    reader.copied(stamp, Some((Layout::I420, samples)), None);
                }
            }
            Event::Chunk { id: 0, .. } => break,
            Event::Start { .. } | Event::Abort(_) => {}
            other => panic!("{other:?}"),
        }
    }
    // It took 20 seconds when each picture was a reason to look at all others.
    assert!(begun.elapsed().as_secs() < 5, "{:?}", begun.elapsed());
}

#[test]
fn after_the_last_picture_comes_the_first() {
    let mut session = Session::new(Video::new(&[20, 20], 2, false, 0), 6, 10, Trouble::default());
    play(&mut session, (0..40).chain(0..40));
    assert_eq!((session.decoder.starts, session.decoder.decoded), (2, 80));
}

#[test]
fn a_step_back_needs_no_decoder_if_the_picture_has_just_been_passed() {
    let mut session = Session::new(Video::new(&[100], 0, false, 0), 0, 20, Trouble::default());
    for (id, time) in [(0, 60), (1, 59), (2, 58), (3, 55)] {
        session.ask(id, time);
        session.rest(&mut in_order);
        assert_eq!(session.answers[&id], Ok(grey(time)));
    }
    assert_eq!(session.decoder.starts, 1);
    // What is far from the wanted picture is not copied: only 10 on either side.
    assert!(session.copied <= 21, "{}", session.copied);
}

/// If nobody wants the pictures in between, the decoder begins with a later key.
#[test]
fn a_leap_leaves_out_what_is_in_between() {
    let mut session = Session::new(Video::new(&[50; 10], 0, false, 0), 4, 20, Trouble::default());
    session.ask(0, 3);
    session.rest(&mut in_order);
    session.ask(1, 402);
    session.rest(&mut in_order);
    assert_eq!(session.answers[&1], Ok(grey(402)));
    assert_eq!(session.decoder.starts, 2);
    assert!(session.decoder.decoded < 60, "{}", session.decoder.decoded);
    assert!(session.fetched < 14, "{}", session.fetched);
}

#[test]
fn what_nobody_wants_any_more_is_not_decoded() {
    let mut session = Session::new(Video::new(&[50; 10], 0, false, 0), 4, 20, Trouble::default());
    for (id, time) in (0..10).map(|step| (step, 49 + 50 * step)) {
        session.ask(id, time);
        session.obey();
        session.go_on(&mut in_order);
        if id < 9 {
            session.reader.cancel(id);
        }
    }
    session.rest(&mut in_order);
    assert_eq!(session.answers.into_iter().collect::<Vec<_>>(), [(9, Ok(grey(499)))]);
    assert!(session.decoder.decoded <= 60, "{}", session.decoder.decoded);
}

#[test]
fn a_decoder_that_breaks_harms_only_what_needs_the_broken_picture() {
    let trouble = Trouble { breaks: Some(25), ..Trouble::default() };
    let mut session = Session::new(Video::new(&[20, 20, 20], 0, false, 0), 0, 10, trouble);
    for time in 0..60 {
        session.ask(time, time);
    }
    session.rest(&mut in_order);
    for time in 0..60 {
        let expected =
            if (25..40).contains(&time) { Err(Failure::Damaged) } else { Ok(grey(time)) };
        assert_eq!(session.answers[&time], expected, "{time}");
    }
    // It breaks twice, until it is clear where, and nobody tries that again.
    assert!(session.decoder.starts <= 5, "{}", session.decoder.starts);

    // Unless somebody asks for it once more, past all caches. The server has a good file now.
    session.trouble.breaks = None;
    session.reader.read(100, Place { level: 0, time: 30, x: 0, y: 0 }, true);
    session.rest(&mut in_order);
    assert_eq!(session.answers[&100], Ok(grey(30)));
}

#[test]
fn what_the_hardware_does_not_manage_is_done_without_it() {
    let trouble = Trouble { breaks: Some(25), is_hardware: true, ..Trouble::default() };
    let mut session = Session::new(Video::new(&[20, 20, 20], 2, true, 0), 3, 10, trouble);
    for time in 0..60 {
        session.ask(time, time);
    }
    session.rest(&mut in_order);
    assert!((0..60).all(|time| session.answers[&time] == Ok(grey(time))), "{:?}", session.answers);
    assert!(session.is_in_software);
}

#[test]
fn a_picture_that_never_comes_out_is_not_waited_for() {
    for time in [30, 59] {
        let trouble = Trouble { swallows: Some(time), ..Trouble::default() };
        let mut session = Session::new(Video::new(&[60], 2, false, 0), 3, 10, trouble);
        for time in 0..60 {
            session.ask(time, time);
        }
        session.rest(&mut in_order);
        let failed: Vec<_> = (0..60).filter(|id| session.answers[id].is_err()).collect();
        assert_eq!(failed, [time]);
        assert_eq!(session.answers[&time], Err(Failure::Damaged));
    }
}

#[test]
fn a_picture_of_another_size_is_damaged() {
    let mut session = Session::new(Video::new(&[5], 0, false, 0), 0, 10, Trouble::default());
    session.ask(0, 0);
    session.obey();
    while session.decoder.out.is_empty() {
        session.go_on(&mut in_order);
    }
    session.decoder.out.clear();
    assert!(!session.reader.came_out(0, WIDTH, HEIGHT + 2));
    session.obey();
    assert_eq!(session.answers[&0], Err(Failure::Damaged));
}

#[test]
fn a_list_of_another_video_is_damaged() {
    let mut session = Session::new(Video::new(&[5], 0, false, 0), 0, 10, Trouble::default());
    for (id, list) in
        [Video::new(&[4], 0, false, 0).list(), vec![1; 15], Vec::new()].into_iter().enumerate()
    {
        let id = u32::try_from(id).unwrap();
        session.ask(id, 0);
        session.obey();
        assert_eq!(session.fetching, [Part::Index]);
        session.fetching.clear();
        session.reader.arrived(Part::Index, list);
        session.obey();
        assert_eq!(session.answers[&id], Err(Failure::Damaged));
    }
}

/// The decoder that was taken away had half of the pictures.
#[test]
fn a_decoder_that_was_taken_away_begins_anew() {
    let mut session = Session::new(Video::new(&[20], 0, false, 0), 3, 5, Trouble::default());
    session.ask(0, 15);
    session.obey();
    while session.decoder.decoded < 8 {
        session.go_on(&mut in_order);
    }
    session.decoder.queue.clear();
    session.decoder.out.clear();
    session.reader.taken_away();
    assert_eq!(session.reader.poll(0), Event::Idle, "the browser needs a moment");
    session.reader.rested();
    session.rest(&mut in_order);
    assert_eq!((session.answers[&0], session.decoder.starts), (Ok(grey(15)), 2));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]

    /// Whatever the video looks like, whatever the decoder keeps back, in whichever order things
    /// happen and whatever goes wrong: everybody gets one answer, and it is the right picture.
    #[test]
    fn everybody_gets_one_answer(
        groups in prop::collection::vec(1_u32..40, 1..6),
        (between, is_open, hidden) in (0_u32..4, any::<bool>(), 0_u32..6),
        cut in prop::option::of(any::<prop::sample::Index>()),
        delay in 0_usize..17,
        room in 0_usize..30,
        asked in prop::collection::vec((any::<prop::sample::Index>(), 0_u32..12, any::<bool>()), 1..40),
        trouble in (prop::option::of(0_u32..150), any::<bool>(), prop::option::of(0_u32..150),
            prop::option::of((0_u32..24, 1_u32..4))),
        order in prop::collection::vec(any::<prop::sample::Index>(), 64),
    ) {
        let video = Video::new(&groups, between, is_open, hidden);
        let cut = cut.map_or(0, |cut| cut.index(video.times() as usize));
        let video = video.cut(u32::try_from(cut).unwrap());
        let times = video.times();
        let (breaks, is_hardware, swallows, fails) = trouble;
        let trouble = Trouble { breaks, is_hardware, swallows, fails };
        let mut session = Session::new(video.clone(), delay, room, trouble.clone());
        let mut turn = 0;
        let mut choose = |count: usize| {
            turn += 1;
            order[turn % order.len()].index(count)
        };
        let mut expected = BTreeMap::new();
        for (id, (time, steps, is_cancelled)) in (0..).zip(&asked) {
            let time = u32::try_from(time.index(times as usize)).unwrap();
            session.ask(id, time);
            session.obey();
            for _ in 0..*steps {
                session.step(&mut choose);
            }
            if *is_cancelled && !session.answers.contains_key(&id) {
                session.reader.cancel(id);
            } else {
                expected.insert(id, time);
            }
        }
        session.rest(&mut choose);
        let answered: Vec<_> = session.answers.keys().collect();
        prop_assert_eq!(answered, expected.keys().collect::<Vec<_>>());
        let is_fine = trouble.breaks.is_none() && trouble.swallows.is_none();
        for (id, answer) in &session.answers {
            match answer {
                Ok(got) => prop_assert_eq!(*got, grey(expected[id])),
                Err(Failure::Server) => prop_assert!(trouble.fails.is_some()),
                Err(failure) => prop_assert!(!is_fine, "{:?}", failure),
            }
        }
    }
}
