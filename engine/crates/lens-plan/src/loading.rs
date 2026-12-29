//! Which blocks to request, in which order, and what to do when a request fails.
//!
//! Only a small part of what is wanted is on its way at any time: about as much as arrives
//! in a quarter of a second, and more if the server is far away. What becomes urgent then
//! never waits behind a long queue.

mod meter;

use std::collections::BTreeMap;

use lens_core::{BlockKey, BlockRequest, BrickShape, Failure, SourceInfo, num};

use crate::quick::{QuickMap, QuickSet};
use meter::Meter;
pub(crate) use meter::Sent;

/// Names one request. Numbers are never used twice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JobId(pub u64);

/// A block to fetch and decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    /// To be named when the block arrives.
    pub id: JobId,
    /// The block.
    pub request: BlockRequest,
    /// Blocks with the same number share chunks of the file. They are best given to the
    /// same worker, which then decodes each chunk once.
    pub affinity: u64,
    /// How urgent it is, from 0 down. A worker with several requests serves the more urgent
    /// ones first, and has little on its way at a time for those from 2 on.
    pub rank: u8,
}

/// Limits for requests in progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadLimits {
    /// Requests at the same time. The first parts of a picture count among themselves, and a slice
    /// does not count those that the server has yet to compute.
    pub jobs: usize,
    /// Decoded size of all requests in progress. The first parts count among themselves here,
    /// too, and the largest of them does not.
    pub bytes: u64,
}

/// Requests for a video at the same time. One reader makes the blocks of a whole picture at once, and a
/// large picture has 40. Requests start only when the screen is refreshed, so if they are for the next
/// picture alone, each delay costs a refresh. Half of them may look ahead, which is as many as the
/// reader takes.
const FILM_JOBS: usize = 128;

impl LoadLimits {
    /// Those for a source.
    pub(crate) const fn suiting(self, info: &SourceInfo) -> Self {
        if info.is_film { Self { jobs: FILM_JOBS, ..self } } else { self }
    }
}

/// One block that is wanted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Wish {
    pub(crate) request: BlockRequest,
    /// Decoded size.
    pub(crate) bytes: u64,
    /// The name of the first chunk it is cut from.
    pub(crate) chunk: u64,
    /// In how many answers its chunks arrive, at most,
    pub(crate) answers: u64,
    /// their decoded size,
    pub(crate) chunk_bytes: u64,
    /// and of what these have inside the picture.
    pub(crate) line_bytes: u64,
    pub(crate) affinity: u64,
    /// Whether the server has to compute it from what is in the file.
    pub(crate) is_computed: bool,
    pub(crate) urgency: Urgency,
}

/// How a block may use the line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Urgency {
    /// Without it there is nothing to see, or it is the rest of a slice that somebody has gone to.
    /// Little else is on its way at the same time.
    First,
    /// Without it there is nothing to see, but another viewport goes first. It comes in portions,
    /// or somebody who goes on in that one would wait for all of it.
    Beside,
    /// The same while an earlier moment is on its way. Somebody scrubs.
    Next,
    /// The details of the slice that has the least to load, and those of the others while the server
    /// computes first parts. They wait neither for these nor for blocks that need the line for long.
    Slice,
    /// Those of the others otherwise, which would only take the line from it, and of volumes.
    Wanted,
    /// Wanted, but gone with the next step: somebody scrubs, or a view that plays is late. These are
    /// loaded only if all of them arrive before that.
    Passing,
    /// What a view that plays shows next. It would come too late if it waited for blocks that need
    /// the line for long, or if it was taken for one of them.
    Step,
    /// Nobody has asked for it yet.
    Ahead,
    /// The same, and nothing shows that somebody will. It is loaded while nothing else is on
    /// its way.
    Guess,
    /// More detail than a volume of its size gets. It is wished for only while nobody waits for
    /// anything else, so it shares the line with nothing but guesses. Its requests end with the
    /// wish.
    Finer,
}

impl Urgency {
    /// 0 is the most urgent.
    pub(crate) const fn rank(self) -> u8 {
        match self {
            Self::First | Self::Beside | Self::Next => 0,
            Self::Slice | Self::Wanted | Self::Step => 1,
            Self::Passing => 2,
            Self::Ahead | Self::Guess | Self::Finer => 3,
        }
    }

    /// Whether somebody has asked for it.
    const fn is_asked(self) -> bool {
        !matches!(self, Self::Step | Self::Ahead | Self::Guess | Self::Finer)
    }
}

/// Requests in progress.
#[derive(Clone, Copy, Debug, Default)]
struct Load {
    jobs: usize,
    /// The memory they take,
    memory: u64,
    /// and that of the largest.
    largest: u64,
    /// What the server has to send for them.
    line: u64,
}

impl Load {
    fn add(&mut self, cost: Cost) {
        self.jobs += 1;
        self.memory = self.memory.saturating_add(cost.memory);
        self.largest = self.largest.max(cost.memory);
        self.line = self.line.saturating_add(cost.line);
    }
}

/// What a block costs.
#[derive(Clone, Copy, Debug)]
struct Cost {
    /// Its decoded size, with that of the chunks it is cut from.
    memory: u64,
    /// What the server has to send. Chunks that are on their way anyway cost nothing.
    line: u64,
    /// In how many answers, at most.
    answers: u64,
    /// Whether it needs the line for long, and leaves room for others all the while.
    is_long: bool,
    /// Whether it is a first part that the server has yet to compute. That leaves the line idle.
    is_computed: bool,
}

/// Who uses the line.
#[derive(Clone, Copy, Debug)]
struct Line {
    limits: LoadLimits,
    /// Everything on its way:
    all: Load,
    /// the parts without which there is nothing to see, what else somebody has asked for, and
    /// what is only looking ahead.
    first: Load,
    asked: Load,
    ahead: Load,
    /// Whether what a slice does not wait for is left out of all of these: blocks that need the
    /// line for long, and first parts that the server has yet to compute.
    is_short: bool,
    /// How many of the latter there are, left out or not.
    computed: usize,
    /// What has probably arrived of the oldest request.
    arrived: u64,
    /// What is enough to keep the line busy,
    window: u64,
    /// and what is so little that the line will be idle before another answer begins.
    least: u64,
    /// Whether details that pass by would arrive before they are gone.
    is_in_time: bool,
}

impl Line {
    fn add(&mut self, urgency: Urgency, cost: Cost) {
        self.computed += usize::from(cost.is_computed);
        if self.is_short && (cost.is_long || cost.is_computed) {
            return;
        }
        self.all.add(cost);
        match urgency {
            Urgency::First | Urgency::Beside | Urgency::Next => self.first.add(cost),
            Urgency::Slice | Urgency::Wanted | Urgency::Passing => self.asked.add(cost),
            Urgency::Step | Urgency::Ahead | Urgency::Guess => self.ahead.add(cost),
            // It ends as soon as there is anything else.
            Urgency::Finer => {}
        }
    }

    /// What the limits count for such a request. First parts wait for nothing but each other.
    fn beside(&self, urgency: Urgency) -> Load {
        if urgency.rank() == 0 { self.first } else { self.all }
    }

    /// What the server has yet to send.
    fn coming(&self) -> u64 {
        self.all.line.saturating_sub(self.arrived)
    }

    /// Whether anything may start at all. A single request may be larger than the limits. There
    /// is nothing to see without all of the first parts, so these do not wait for such a large
    /// one, and for each other only beside another viewport.
    fn is_open(&self, urgency: Urgency, cost: Cost) -> bool {
        let beside = self.beside(urgency);
        let taken = beside.memory - if urgency.rank() == 0 { beside.largest } else { 0 };
        let is_free = match urgency {
            Urgency::First => true,
            Urgency::Beside => {
                let portion = self.window.saturating_mul(PORTION);
                beside.jobs == 0 || beside.line.saturating_add(cost.line) <= portion
            }
            _ => false,
        };
        let coming = Load { line: self.coming(), ..beside };
        self.all.jobs == 0
            || beside.jobs < self.limits.jobs
                && taken.saturating_add(cost.memory) <= self.limits.bytes
                && (is_free || self.is_below(coming, cost, 1))
    }

    /// Whether some of the requests leave room for another one in their part of the window. If
    /// the line would be idle otherwise, one may be larger. One that brings many answers may not:
    /// they would take the line from what is still coming.
    fn is_below(&self, load: Load, cost: Cost, part: u8) -> bool {
        load.jobs * usize::from(part) < self.limits.jobs
            && (cost.line == 0
                || load.line.saturating_add(cost.line) <= self.window / u64::from(part)
                || self.coming() <= self.least && (cost.line <= self.window || cost.answers <= FEW))
    }

    fn has_room(&self, urgency: Urgency, cost: Cost) -> bool {
        match urgency {
            Urgency::First | Urgency::Beside => true,
            // Moments that share the line arrive together, and only the last of them is seen.
            Urgency::Next => self.is_below(self.first, cost, 2),
            // Cut from a tile of every image, one of them would hold up whoever goes on.
            Urgency::Guess
                if self.first.jobs + self.asked.jobs > 0
                    || cost.line > self.window.saturating_mul(PORTION) =>
            {
                false
            }
            // The first picture hardly shares the line, also if it has yet to be computed.
            _ if self.first.jobs + self.computed > 0 => {
                let jobs = self.asked.jobs + self.ahead.jobs;
                let line = self.asked.line.saturating_add(self.ahead.line);
                self.is_below(Load { jobs, line, ..self.all }, cost, 4)
            }
            Urgency::Slice | Urgency::Wanted | Urgency::Finer => true,
            Urgency::Passing => self.is_in_time,
            // This leaves room for what comes next.
            Urgency::Step | Urgency::Ahead | Urgency::Guess => {
                self.ahead.jobs == 0 || self.is_below(self.ahead, cost, 2)
            }
        }
    }
}

impl Wish {
    fn block(&self) -> BlockId {
        (self.request.brick, self.request.key)
    }
}

/// The chunks that are on their way, by the first chunk of the requests that need them.
#[derive(Debug, Default)]
struct Chunks(QuickMap<u64, Chunk>);

#[derive(Debug, Default)]
struct Chunk {
    /// The requests that begin with it,
    jobs: usize,
    /// and what the server has to send for the largest of them.
    bytes: u64,
}

impl Chunks {
    /// `window` is what keeps the line busy.
    fn cost(&self, wish: &Wish, window: u64) -> Cost {
        let line = wish.line_bytes.max(wish.bytes);
        let answers = wish.answers;
        // Also if its chunks are on their way for another block: they are fetched for both.
        let may_be_long = wish.urgency.rank() > 0 && wish.urgency != Urgency::Step;
        // Somebody waits for the slice. Cut from small cubes, a block of it may need a portion.
        let times = if wish.urgency == Urgency::Slice { PORTION } else { 1 };
        let is_long = may_be_long && line > window.saturating_mul(times) && answers > FEW;
        let is_computed = wish.urgency.rank() == 0 && wish.is_computed;
        match self.0.get(&wish.chunk) {
            Some(chunk) => {
                let line = line.saturating_sub(chunk.bytes);
                Cost { memory: wish.bytes, line, answers, is_long, is_computed }
            }
            None => {
                let memory = wish.chunk_bytes.max(wish.bytes);
                Cost { memory, line, answers, is_long, is_computed }
            }
        }
    }

    fn add(&mut self, chunk: u64, cost: Cost) {
        let chunk = self.0.entry(chunk).or_default();
        chunk.jobs += 1;
        chunk.bytes = chunk.bytes.saturating_add(cost.line);
    }

    fn remove(&mut self, name: u64) {
        if let Some(chunk) = self.0.get_mut(&name) {
            chunk.jobs -= 1;
            if chunk.jobs == 0 {
                self.0.remove(&name);
            }
        }
    }
}

type BlockId = (BrickShape, BlockKey);

/// How long an unwanted request may go on. Most of its way is behind it, and people who
/// scrub come back.
const PATIENCE_MS: f64 = 1000.0;
/// When nothing has arrived for this long, the requests on their way have failed. A host hears
/// sooner of a server that says nothing. This is for requests that the host has lost.
const ANSWER_MS: f64 = 30_000.0;
/// Only whole blocks arrive here, so there is more time for large ones: as much as they take on
/// a line with half a megabit per second. This is in bytes per millisecond.
const SLOWEST: f64 = 62.5;
/// Failures before a block is given up.
const TRIES: u32 = 4;
/// Waiting time after the first failure. It doubles each time.
const BACKOFF_MS: f64 = 500.0;
/// The longest waiting time while the server cannot be reached. Somebody who is back sees until
/// then what was there before, and cannot hurry it.
const LONGEST_MS: f64 = 5000.0;
/// Requests in progress amount to what arrives in this time, and in the time that a request
/// takes to the server and back. A line to a distant server would otherwise be idle.
const WINDOW_MS: f64 = 250.0;
/// They are not limited below this size.
const WINDOW_BYTES: u64 = 2 << 20;
/// A portion of the first parts is so many times as much. With half of that, a whole volume takes
/// noticeably longer.
const PORTION: u64 = 4;
/// The next request leaves so long before the line would be idle, beside the time for its way.
const SPARE_MS: f64 = 30.0;
/// So many answers at the same time do not hold up others for long.
const FEW: u64 = 4;
/// The rank of a block that needs the line for long, if it is not lower anyway.
const LONG_RANK: u8 = 2;
/// While all that arrives was in a cache, so much more is requested at once of what a picture
/// lacks, one more with each answer. The first that was not in the cache ends it.
const CACHED: u64 = 5;

#[derive(Debug)]
struct Active {
    block: BlockId,
    /// Whether it brings more detail than a volume of its size gets.
    is_finer: bool,
    /// The name of its first chunk.
    chunk: u64,
    cost: Cost,
    started: f64,
    /// What the server had sent until then, for all requests.
    sent_before: u64,
    /// What the server has sent for it, if the host says so.
    sent: Option<Sent>,
    unwanted_since: Option<f64>,
}

/// A block, or everything, that has failed.
#[derive(Clone, Copy, Debug)]
struct Trouble {
    failure: Failure,
    failures: u32,
    /// When to try again. `None` is never.
    retry: Option<f64>,
}

impl Trouble {
    fn is_over(&self, now: f64) -> bool {
        self.retry.is_some_and(|at| at <= now)
    }
}

/// What follows from the latest wishes.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Changes {
    pub(crate) start: Vec<Job>,
    pub(crate) cancel: Vec<JobId>,
    /// When to look again, even if nothing happens until then.
    pub(crate) wake: Option<f64>,
}

impl Changes {
    fn wake_at(&mut self, time: f64) {
        self.wake = Some(self.wake.map_or(time, |t| t.min(time)));
    }
}

#[derive(Debug)]
pub(crate) struct Loader {
    limits: LoadLimits,
    next: u64,
    jobs: BTreeMap<JobId, Active>,
    /// The blocks on their way.
    loading: QuickMap<BlockId, JobId>,
    chunks: Chunks,
    trouble: QuickMap<BlockId, Trouble>,
    /// What keeps every request from working.
    halt: Option<Trouble>,
    /// When anything was heard from the server for the last time.
    heard_at: f64,
    /// When whoever makes the blocks said for the last time that this takes long.
    alive_at: f64,
    /// What the server has sent so far,
    sent: u64,
    /// and how many of the last requests were answered without it.
    cached: u64,
    meter: Meter,
}

impl Loader {
    pub(crate) fn new(limits: LoadLimits) -> Self {
        Self {
            limits,
            next: 1,
            jobs: BTreeMap::new(),
            loading: QuickMap::default(),
            chunks: Chunks::default(),
            trouble: QuickMap::default(),
            halt: None,
            heard_at: 0.0,
            alive_at: 0.0,
            sent: 0,
            cached: 0,
            meter: Meter::default(),
        }
    }

    /// Changes how much may be on its way.
    pub(crate) const fn limit(&mut self, limits: LoadLimits) {
        self.limits = limits;
    }

    /// Starts the first wishes there is room for and cancels what nobody wants any more.
    /// `wishes` name each block once, the most urgent first.
    pub(crate) fn update(&mut self, wishes: &[Wish], now: f64) -> Changes {
        let mut changes = Changes::default();
        self.meter.look(now);
        self.end_jobs(wishes, now, &mut changes);
        self.start_jobs(wishes, now, &mut changes);
        if let Some(job) = self.jobs.values().next() {
            changes.wake_at(now + Meter::LOOK_MS);
            changes.wake_at(job.started.max(self.last_sign()) + self.patience());
        }
        if let Some(oldest) = self.oldest() {
            self.meter.is_busy(now, oldest.started);
        }
        changes
    }

    /// How long the line is busy with so many bytes, if that is known.
    pub(crate) fn busy_ms(&self, bytes: u64) -> Option<f64> {
        self.meter.takes_ms(bytes)
    }

    /// What may be on its way at once of the first parts beside another viewport.
    pub(crate) fn portion(&self) -> u64 {
        self.window(WINDOW_MS + self.meter.trip_ms()).saturating_mul(PORTION)
    }

    /// How long it takes until so many bytes are here, as far as that is known.
    pub(crate) fn takes_ms(&self, bytes: u64) -> f64 {
        self.meter.trip_ms() + self.meter.takes_ms(bytes).unwrap_or(0.0)
    }

    /// What arrives in this time.
    fn window(&self, ms: f64) -> u64 {
        self.meter.brings(ms, WINDOW_BYTES, self.limits.bytes)
    }

    /// There is somebody who works on the requests, although nothing has arrived.
    pub(crate) const fn alive(&mut self, now: f64) {
        self.alive_at = now;
    }

    const fn last_sign(&self) -> f64 {
        self.heard_at.max(self.alive_at)
    }

    /// How long nothing may arrive before the requests on their way have failed.
    fn patience(&self) -> f64 {
        let bytes = self.chunks.0.values().map(|chunk| chunk.bytes).fold(0, u64::saturating_add);
        ANSWER_MS + num::count(bytes) / SLOWEST
    }

    fn start_jobs(&mut self, wishes: &[Wish], now: f64, changes: &mut Changes) {
        if let Some(halt) = self.halt.filter(|halt| !halt.is_over(now)) {
            if let Some(at) = halt.retry {
                changes.wake_at(at);
            }
            return;
        }
        let (mut line, mut short) = self.lines(wishes, now);
        let (mut is_full, mut is_behind, mut is_waiting) = (false, false, false);
        let mut is_slice_waiting = false;
        for wish in wishes {
            // Somebody who looks at a slice, or lets the view play, does not wait for all that is
            // on its way. First parts that the server has yet to compute hold up neither these nor
            // other first parts, and take no request from them.
            let is_slice = matches!(wish.urgency, Urgency::Slice | Urgency::Step);
            let is_first = is_slice || wish.urgency.rank() == 0;
            let passes_computed = line.computed > 0 && is_first && !wish.is_computed;
            let may_pass = is_slice || passes_computed;
            // Nothing else may take the place of what comes next. Only blocks that are cut from
            // chunks on their way cost nothing, and these leave some of the requests to others.
            let part = if is_full || is_behind { 2 } else { 1 };
            let counted = if passes_computed { &short } else { &line };
            if counted.beside(wish.urgency).jobs * part >= self.limits.jobs {
                if line.computed == 0 {
                    break;
                }
                continue;
            }
            let block = wish.block();
            if self.is_loading(&block) {
                continue;
            }
            if let Some(trouble) = self.trouble.get(&block).filter(|t| !t.is_over(now)) {
                if let Some(at) = trouble.retry {
                    changes.wake_at(at);
                }
                continue;
            }
            let whole = self.chunks.cost(wish, line.window);
            let is_wanted =
                matches!(wish.urgency, Urgency::Slice | Urgency::Wanted | Urgency::Finer);
            let at_once = 1 + if is_wanted { self.cached.min(CACHED) } else { 0 };
            let cost = Cost { line: whole.line / at_once, ..whole };
            let overtakes = may_pass && !cost.is_long;
            if cost.line > 0 && (is_full || is_behind && !overtakes) {
                continue;
            }
            let seen = if overtakes { &short } else { &line };
            let is_open = seen.is_open(wish.urgency, cost);
            if !is_open || !seen.has_room(wish.urgency, cost) {
                is_waiting = true;
                is_slice_waiting |= overtakes;
                if !is_open || wish.urgency == Urgency::Next {
                    // What waits for something that slices do not wait for lets those go first.
                    let is_aside = line.all.jobs > short.all.jobs;
                    if is_aside && !overtakes && (wish.urgency.rank() > 0 || wish.is_computed) {
                        is_behind = true;
                    } else {
                        is_full = true;
                    }
                }
                continue;
            }
            line.add(wish.urgency, cost);
            short.add(wish.urgency, cost);
            let id = JobId(self.next);
            self.next += 1;
            self.loading.insert(block, id);
            self.chunks.add(wish.chunk, whole);
            let job = Active {
                block,
                is_finer: wish.urgency == Urgency::Finer,
                chunk: wish.chunk,
                cost,
                started: now,
                sent_before: self.sent,
                sent: None,
                unwanted_since: None,
            };
            self.jobs.insert(id, job);
            let rank = wish.urgency.rank().max(if cost.is_long { LONG_RANK } else { 0 });
            let (request, affinity) = (wish.request, wish.affinity);
            changes.start.push(Job { id, request, affinity, rank });
        }
        if self.jobs.is_empty() {
            // The pause is over, and there is nothing to try it with.
            self.halt = None;
        }
        let line = if is_slice_waiting { short } else { line };
        let until = line.coming().saturating_sub(line.least);
        if is_waiting && (1..=self.arrived(now).1).contains(&until) {
            // Another request can start before anything arrives.
            if let Some(ms) = self.meter.takes_ms(until) {
                changes.wake_at(now + ms + 1.0);
            }
        }
    }

    /// Who uses the line now, and the same without what a slice does not wait for.
    fn lines(&self, wishes: &[Wish], now: f64) -> (Line, Line) {
        let trip = self.meter.trip_ms();
        let mut line = Line {
            limits: self.limits,
            all: Load::default(),
            first: Load::default(),
            asked: Load::default(),
            ahead: Load::default(),
            is_short: false,
            computed: 0,
            arrived: self.arrived(now).0,
            window: self.window(WINDOW_MS + trip),
            least: self.meter.brings(SPARE_MS + trip, 0, self.limits.bytes),
            is_in_time: true,
        };
        // What has arrived belongs to the oldest request.
        let is_aside = |job: &Active| job.cost.is_long || job.cost.is_computed;
        let arrived = if self.oldest().is_some_and(is_aside) { 0 } else { line.arrived };
        let mut short = Line { arrived, is_short: true, ..line };
        let mut add = |urgency, cost: Cost| {
            line.add(urgency, cost);
            short.add(urgency, cost);
        };
        let mut passing = 0_u64;
        let mut chunks = QuickSet::default();
        for wish in wishes {
            if let Some(job) = self.loading.get(&wish.block()).and_then(|id| self.jobs.get(id)) {
                add(wish.urgency, job.cost);
            }
            if wish.urgency == Urgency::Passing {
                let is_new = chunks.insert(wish.chunk);
                let bytes = if is_new { wish.line_bytes.max(wish.bytes) } else { wish.bytes };
                passing = passing.saturating_add(bytes);
            }
        }
        // Requests that nobody wants any more still use the line.
        for job in self.jobs.values().filter(|job| job.unwanted_since.is_some()) {
            add(Urgency::Ahead, job.cost);
        }
        line.is_in_time = passing <= self.window(WINDOW_MS) / 4;
        (line, short)
    }

    /// The request that the server is answering, if they are answered in turn. What it has yet to
    /// compute comes later.
    fn oldest(&self) -> Option<&Active> {
        self.jobs.values().min_by_key(|job| (job.cost.line == 0, job.cost.is_computed))
    }

    /// What has probably arrived of the oldest request, and what is missing. Blocks are handed
    /// over as a whole.
    fn arrived(&self, now: f64) -> (u64, u64) {
        let Some(oldest) = self.oldest() else { return (0, 0) };
        let begin = self.heard_at.max(oldest.started + self.meter.trip_ms());
        let arrived = self.meter.brings((now - begin).max(0.0), 0, oldest.cost.line);
        (arrived, oldest.cost.line - arrived)
    }

    /// Cancels requests that nobody wants, and those that get no answer.
    fn end_jobs(&mut self, wishes: &[Wish], now: f64, changes: &mut Changes) {
        let wanted: QuickSet<BlockId> = wishes.iter().map(Wish::block).collect();
        let (last_sign, patience) = (self.last_sign(), self.patience());
        let mut silent = Vec::new();
        for (&id, job) in &mut self.jobs {
            if now >= job.started.max(last_sign) + patience {
                silent.push(id);
            }
            if wanted.contains(&job.block) {
                job.unwanted_since = None;
                continue;
            }
            // Whoever goes on needs the line for something else than more detail.
            let grace = if job.is_finer { 0.0 } else { PATIENCE_MS };
            let end = *job.unwanted_since.get_or_insert(now) + grace;
            if now >= end {
                changes.cancel.push(id);
            } else {
                changes.wake_at(end);
            }
        }
        for id in &changes.cancel {
            self.remove(*id);
        }
        for id in silent {
            if self.jobs.contains_key(&id) {
                changes.cancel.push(id);
                self.failed(id, Failure::Server, now);
            }
        }
    }

    fn remove(&mut self, id: JobId) -> Option<Active> {
        let job = self.jobs.remove(&id)?;
        self.loading.remove(&job.block);
        self.chunks.remove(job.chunk);
        Some(job)
    }

    /// The host says what the server has sent for a request. Otherwise all of it counts.
    pub(crate) fn sent(&mut self, id: JobId, sent: Sent) {
        if let Some(job) = self.jobs.get_mut(&id) {
            job.sent = Some(sent);
        }
    }

    /// A block has arrived.
    pub(crate) fn finished(&mut self, id: JobId, now: f64) {
        if let Some(job) = self.remove(id) {
            self.heard_at = now;
            let sent = job.sent.unwrap_or(Sent { bytes: job.cost.line, after_ms: None });
            self.sent = self.sent.saturating_add(sent.bytes);
            let is_cached = job.sent.is_some() && self.sent == job.sent_before;
            self.cached = if is_cached { self.cached + 1 } else { 0 };
            self.meter.arrived(sent, now - job.started);
            self.trouble.remove(&job.block);
            // What was in a cache does not tell whether the server can be reached.
            if !is_cached || sent.after_ms.is_some() {
                self.halt = None;
            }
        }
    }

    /// A request has failed.
    pub(crate) fn failed(&mut self, id: JobId, failure: Failure, now: f64) {
        let Some(job) = self.remove(id) else { return };
        self.heard_at = now;
        let pause = |failures: u32| BACKOFF_MS * f64::from(1_u32 << failures.min(10));
        if failure.concerns_all() {
            let before = self.halt;
            if before.is_some_and(|halt| !halt.is_over(now) && halt.failure >= failure) {
                // One of several that were on their way when it happened.
                return;
            }
            let failures = before.map_or(1, |halt| halt.failures + 1);
            let retry =
                (failure == Failure::Offline).then(|| now + pause(failures).min(LONGEST_MS));
            self.halt = Some(Trouble { failure, failures, retry });
            return;
        }
        if self.halt.is_some_and(|halt| halt.is_over(now)) {
            // There is a server, whatever is wrong with it.
            self.halt = None;
        }
        let failures = self.trouble.get(&job.block).map_or(1, |trouble| trouble.failures + 1);
        let again = failure == Failure::Server && failures < TRIES;
        let retry = again.then(|| now + pause(failures - 1));
        self.trouble.insert(job.block, Trouble { failure, failures, retry });
    }

    /// Whether nothing has failed.
    pub(crate) fn is_well(&self) -> bool {
        self.halt.is_none() && self.trouble.is_empty()
    }

    /// Whether something keeps this block from arriving now. It may be tried again.
    pub(crate) fn has_failed(&self, block: &BlockId) -> bool {
        self.halt.is_some() || self.trouble.contains_key(block)
    }

    /// Whether this block will not arrive unless somebody does something about it.
    pub(crate) fn has_given_up(&self, block: &BlockId) -> bool {
        self.is_broken(block) || self.is_stopped()
    }

    /// Whether it is this block itself that cannot be loaded.
    pub(crate) fn is_broken(&self, block: &BlockId) -> bool {
        self.trouble.get(block).is_some_and(|trouble| trouble.retry.is_none())
    }

    /// Whether somebody waits for a wish. For what has failed they may wait for good.
    pub(crate) fn is_awaited(&self, wish: &Wish) -> bool {
        !matches!(wish.urgency, Urgency::Guess | Urgency::Finer)
            && !self.trouble.contains_key(&wish.block())
    }

    /// Whether a block is on its way.
    pub(crate) fn is_loading(&self, block: &BlockId) -> bool {
        self.loading.contains_key(block)
    }

    /// Whether nothing more is requested.
    fn is_stopped(&self) -> bool {
        self.halt.is_some_and(|halt| halt.retry.is_none())
    }

    /// The most serious problem with anything that was asked for.
    pub(crate) fn problem(&self, wishes: &[Wish]) -> Option<Failure> {
        let of_block = |wish: &Wish| self.trouble.get(&wish.block()).map(|t| t.failure);
        let mut asked = wishes.iter().filter(|wish| wish.urgency.is_asked()).peekable();
        // While nothing is missing, nobody needs a connection. And one that is lost among many is
        // no problem yet: there is a new one after the first pause.
        let is_missed = asked.peek().is_some();
        let counts = |halt: &Trouble| halt.retry.is_none() || (is_missed && halt.failures > 1);
        let halt = self.halt.filter(counts).map(|halt| halt.failure);
        halt.max(asked.filter_map(of_block).max())
    }

    /// Requests in progress.
    pub(crate) fn active(&self) -> usize {
        self.jobs.len()
    }

    /// Gives everything that failed another chance.
    pub(crate) fn retry(&mut self) {
        self.trouble.clear();
        self.halt = None;
    }

    /// Forgets everything and returns the requests to cancel. What is known about the line
    /// stays.
    pub(crate) fn clear(&mut self) -> Vec<JobId> {
        self.loading.clear();
        self.chunks = Chunks::default();
        self.retry();
        std::mem::take(&mut self.jobs).into_keys().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lens_core::{BlockShape, glam::UVec3};
    use proptest::prelude::*;

    /// Four of these fill the smallest window.
    const BLOCK: u64 = WINDOW_BYTES / 4;

    fn wish(x: u32) -> Wish {
        Wish {
            request: BlockRequest {
                brick: BrickShape::CUBE,
                shape: BlockShape { bricks: UVec3::ONE, channels: 1, times: 1 },
                key: BlockKey { level: 0, time: 0, channel: 0, coord: [x, 0, 0] },
            },
            bytes: BLOCK,
            chunk: u64::from(x),
            answers: 1,
            chunk_bytes: BLOCK,
            line_bytes: BLOCK,
            affinity: u64::from(x),
            is_computed: false,
            urgency: Urgency::Wanted,
        }
    }

    fn wishes(blocks: impl IntoIterator<Item = u32>) -> Vec<Wish> {
        blocks.into_iter().map(wish).collect()
    }

    fn with(urgency: Urgency, blocks: impl IntoIterator<Item = u32>) -> Vec<Wish> {
        blocks.into_iter().map(|x| Wish { urgency, ..wish(x) }).collect()
    }

    /// A block of a volume that is cut from many large images.
    fn long(x: u32) -> Wish {
        Wish { chunk_bytes: 12 * BLOCK, line_bytes: 12 * BLOCK, answers: 64, ..wish(x) }
    }

    fn loader(jobs: usize, blocks: u64) -> Loader {
        Loader::new(LoadLimits { jobs, bytes: blocks * BLOCK })
    }

    fn started(changes: &Changes) -> Vec<u32> {
        changes.start.iter().map(|job| job.request.key.coord[0]).collect()
    }

    #[test]
    fn the_most_urgent_blocks_start_first_and_once() {
        let mut loader = loader(2, 100);
        let first = loader.update(&wishes([5, 1, 3]), 0.0);
        assert_eq!(started(&first), [5, 1]);
        assert_eq!(started(&loader.update(&wishes([5, 1, 3]), 1.0)), [0; 0]);
        loader.finished(first.start[0].id, 1.0);
        assert_eq!(started(&loader.update(&wishes([1, 3]), 2.0)), [3]);
    }

    #[test]
    fn memory_limits_the_requests_but_one_always_runs() {
        assert_eq!(started(&loader(9, 2).update(&wishes(0..9), 0.0)), [0, 1]);
        assert_eq!(started(&loader(9, 0).update(&wishes(0..9), 0.0)), [0]);
    }

    /// Chunks at the edge of a picture are mostly empty.
    #[test]
    fn chunks_without_much_in_them_travel_together() {
        let edge = |x: u32| Wish { bytes: BLOCK / 8, line_bytes: BLOCK / 8, ..wish(x) };
        let all: Vec<_> = (0..40).map(edge).collect();
        assert_eq!(loader(100, 100).update(&all, 0.0).start.len(), 32);
        assert_eq!(loader(100, 10).update(&all, 0.0).start.len(), 10, "each takes its memory");
    }

    #[test]
    fn a_fast_line_gets_more_requests() {
        let running = |blocks_per_ms: f64| {
            let mut loader = loader(1000, 128);
            let mut jobs = std::collections::VecDeque::new();
            let (mut arrived, mut most) = (0.0, 0);
            for tick in 0..400 {
                let now = f64::from(tick) * 5.0;
                arrived += blocks_per_ms * 5.0;
                while arrived >= 1.0 {
                    arrived -= 1.0;
                    if let Some(id) = jobs.pop_front() {
                        loader.finished(id, now);
                    }
                }
                let first = tick * 1000;
                let changes = loader.update(&wishes(first..first + 200), now);
                for job in &changes.start {
                    jobs.push_back(job.id);
                }
                jobs.retain(|id| !changes.cancel.contains(id));
                most = loader.active();
            }
            most
        };
        assert_eq!(running(0.001), 4, "never below the smallest window");
        assert!((22..=30).contains(&running(0.1)), "a quarter of a second is 25 blocks");
        assert_eq!(running(10.0), 128);
    }

    #[test]
    fn looking_ahead_leaves_room_for_what_is_asked_for() {
        let mut loader = loader(100, 100);
        let ahead = with(Urgency::Ahead, 0..9);
        assert_eq!(started(&loader.update(&ahead, 0.0)), [0, 1]);
        let both = [wishes(20..29), ahead].concat();
        assert_eq!(started(&loader.update(&both, 1.0)), [20, 21]);
    }

    #[test]
    fn chunks_that_are_on_their_way_cost_nothing_more() {
        let mut loader = loader(100, 100);
        let deep =
            |x: u32, chunk| Wish { bytes: BLOCK / 8, line_bytes: 3 * BLOCK, chunk, ..wish(x) };
        let all = [deep(0, 7), deep(1, 7), deep(2, 8), deep(3, 7)];
        let first = loader.update(&all[..2], 0.0);
        assert_eq!(started(&first), [0, 1], "cut from the same chunks");
        assert_eq!(started(&loader.update(&all, 1.0)), [3], "others have to wait");
        loader.finished(first.start[0].id, 2.0);
        assert_eq!(started(&loader.update(&all[1..], 2.0)), [2]);
    }

    #[test]
    fn a_block_that_needs_more_chunks_than_those_on_their_way_costs_the_rest() {
        let mut loader = loader(100, 100);
        let cut = |x: u32, blocks| Wish { line_bytes: blocks * BLOCK, chunk: 7, ..wish(x) };
        let all = [cut(0, 1), cut(1, 9), cut(2, 3), cut(3, 9), cut(4, 1)];
        let first = loader.update(&all, 0.0);
        assert_eq!(started(&first), [0, 4], "nothing overtakes what has to wait");
        for job in &first.start {
            loader.finished(job.id, 1.0);
        }
        assert_eq!(started(&loader.update(&[all[1], all[3], wish(5)], 1.0)), [1, 3]);
    }

    /// Blocks that cost nothing could take every request there is.
    #[test]
    fn blocks_of_chunks_on_their_way_leave_requests_to_others() {
        let mut loader = loader(10, 1000);
        let same = |x: u32| Wish { line_bytes: 9 * BLOCK, chunk: 7, ..wish(x) };
        let mut all: Vec<_> = [same(0), wish(50)].into_iter().chain((1..40).map(same)).collect();
        assert_eq!(started(&loader.update(&all, 0.0)), [0, 1, 2, 3, 4]);
        all.insert(0, Wish { urgency: Urgency::First, ..wish(60) });
        assert_eq!(started(&loader.update(&all, 1.0)), [60]);
    }

    /// Large chunks from a server whose answers begin after `trip`, and take `each` to arrive.
    /// Nobody looks more often than the loader asks for.
    #[test]
    fn a_line_is_not_idle_between_large_chunks() {
        const LARGER: u64 = 3 * WINDOW_BYTES;
        for (trip, each, bytes) in [
            (20.0, 330.0, WINDOW_BYTES),
            (100.0, 330.0, WINDOW_BYTES),
            (200.0, 90.0, WINDOW_BYTES),
            (100.0, 1000.0, LARGER),
        ] {
            let large = |x: u32| Wish { bytes, ..wish(x) };
            let mut loader = loader(24, 1000);
            let mut open = std::collections::VecDeque::new();
            let (mut now, mut free_at, mut done, mut most) = (0.0_f64, 0.0_f64, 0, 0);
            while done < 40 {
                let all: Vec<_> = (done..done + 9).map(large).collect();
                let changes = loader.update(&all, now);
                for job in changes.start {
                    free_at = free_at.max(now + trip) + each;
                    open.push_back((free_at, job.id));
                }
                most = most.max(open.len());
                now = open[0].0.min(changes.wake.unwrap());
                while open.front().is_some_and(|(at, _)| *at <= now) {
                    let (_, id) = open.pop_front().unwrap();
                    loader.sent(id, Sent { bytes, after_ms: Some(trip) });
                    loader.finished(id, now);
                    done += 1;
                }
            }
            let idle = now - 40.0 * each;
            assert!(idle < 4.0 * trip, "idle for {idle} of {now} ms, {trip} ms away");
            let enough = 2.0 + (WINDOW_MS + trip) / each;
            assert!(num::count(most as u64) <= enough, "{most} at the same time, {trip} ms away");
        }
    }

    /// Somebody opens a file again.
    #[test]
    fn what_a_cache_has_is_requested_together() {
        let large = |x: u32| Wish { bytes: WINDOW_BYTES, ..wish(x) };
        let mut loader = loader(24, 1000);
        // The number of requests at the time of each answer.
        let mut together = |blocks: std::ops::Range<u32>, bytes| {
            let mut answer = |x: u32| {
                let all: Vec<_> = (x..x + 30).map(large).collect();
                loader.update(&all, f64::from(x));
                let (count, first) = (loader.active(), *loader.jobs.keys().next().unwrap());
                loader.sent(first, Sent { bytes, after_ms: (bytes > 0).then_some(20.0) });
                loader.finished(first, f64::from(x) + 0.5);
                count
            };
            blocks.map(&mut answer).collect::<Vec<_>>()
        };
        let counts = together(0..12, 0);
        assert!(counts.is_sorted() && counts[0] == 1 && counts[11] == 6, "{counts:?}");
        let counts = together(12..24, WINDOW_BYTES);
        assert_eq!(counts[..7], [6, 5, 4, 3, 2, 1, 1], "the first that was not in it ends it");
    }

    #[test]
    fn a_host_that_says_nothing_has_no_cache() {
        let mut loader = loader(24, 1000);
        let same = |x: u32| Wish { chunk: 7, ..wish(x) };
        let large = |x: u32| Wish { bytes: WINDOW_BYTES, ..wish(x) };
        let jobs = loader.update(&[same(0), same(1), same(2)], 0.0).start;
        // Neither of them cost anything.
        loader.finished(jobs[1].id, 1.0);
        loader.finished(jobs[2].id, 1.0);
        assert_eq!(started(&loader.update(&[same(0), large(10), large(11)], 1.0)), [0; 0]);
    }

    /// The first of several blocks counts for a chunk. The others go on without it.
    #[test]
    fn a_line_is_busy_with_a_chunk_after_its_first_block_is_cancelled() {
        let mut loader = loader(24, 1000);
        let same = |x: u32| Wish { chunk: 7, ..wish(x) };
        let jobs = loader.update(&[same(0), same(1)], 0.0).start;
        for now in (100..10_000).step_by(100) {
            loader.update(&[same(1)], now.into());
        }
        assert_eq!(loader.active(), 1);
        loader.sent(jobs[1].id, Sent { bytes: 2_000_000, after_ms: None });
        loader.finished(jobs[1].id, 10_000.0);
        loader.update(&[], 10_000.0);
        assert_eq!(loader.meter.brings(1000.0, 0, 1 << 30), 200_000);
    }

    #[test]
    fn details_that_pass_by_are_loaded_only_if_they_arrive_in_time() {
        let mut loader = loader(100, 100);
        assert_eq!(started(&loader.update(&with(Urgency::Passing, 0..2), 0.0)), [0; 0]);
        assert_eq!(started(&loader.update(&with(Urgency::Passing, [5]), 0.0)), [5]);
        assert_eq!(started(&loader.update(&wishes(0..9), 1.0)), [0, 1, 2], "at rest");
    }

    #[test]
    fn looking_ahead_gets_its_share_when_it_is_more_urgent() {
        let mut loader = loader(100, 100);
        let jobs = loader.update(&wishes(20..29), 0.0).start;
        assert_eq!(jobs.len(), 4);
        for job in &jobs[..3] {
            loader.finished(job.id, 1.0);
        }
        let both = [with(Urgency::Ahead, 0..9), wishes(20..29)].concat();
        assert_eq!(started(&loader.update(&both, 1.0)), [0, 1, 20]);
    }

    #[test]
    fn the_first_picture_hardly_shares_the_line() {
        let mut loader = loader(100, 100);
        let all = [with(Urgency::First, [0]), wishes(20..29), with(Urgency::Ahead, 40..49)];
        let changes = loader.update(&all.concat(), 0.0);
        assert_eq!(started(&changes), [0, 20], "a quarter of the window");
        loader.finished(changes.start[0].id, 9.0);
        assert_eq!(started(&loader.update(&all[1..].concat(), 9.0)), [21, 22, 23]);
    }

    /// It may be cut from many large planes, and then be on its way for a long time.
    #[test]
    fn the_first_parts_do_not_wait_for_a_request_that_takes_all_memory() {
        let mut loader = loader(100, 10);
        let large = Wish { chunk_bytes: 12 * BLOCK, line_bytes: 12 * BLOCK, ..wish(50) };
        let with_large = |blocks: Vec<Wish>| [blocks, vec![large]].concat();
        assert_eq!(started(&loader.update(&[large], 0.0)), [50]);
        assert_eq!(started(&loader.update(&with_large(wishes(20..29)), 1.0)), [0; 0]);
        let first = loader.update(&with_large(with(Urgency::First, 0..29)), 1.0);
        assert_eq!(started(&first), (0..11).collect::<Vec<_>>(), "they have memory of their own");
    }

    #[test]
    fn the_first_parts_do_not_wait_for_a_free_request() {
        let mut loader = loader(4, 100);
        assert_eq!(started(&loader.update(&wishes(0..9), 0.0)), [0, 1, 2, 3]);
        let all = [with(Urgency::First, 20..29), wishes(0..9)].concat();
        assert_eq!(started(&loader.update(&all, 1.0)), [20, 21, 22, 23]);
    }

    /// Its images take seconds. Whatever else belongs to the volume waits for them, but not a slice
    /// that somebody looks at.
    #[test]
    fn a_slice_does_not_wait_for_a_long_block() {
        let mut loader = loader(100, 10);
        let first = loader.update(&[long(50), long(51)], 0.0);
        assert_eq!(started(&first), [50], "they wait for each other");
        assert_eq!(first.start[0].rank, LONG_RANK);
        let slice = with(Urgency::Slice, 0..9);
        let all = [wishes(20..22), slice, vec![long(50)]].concat();
        let next = loader.update(&all, 1.0);
        assert_eq!(started(&next), [0, 1, 2, 3], "as much as if there was no such block");
        assert!(next.start.iter().all(|job| job.rank < LONG_RANK));
        let both = [vec![long(50)], with(Urgency::Slice, 0..9)].concat();
        let together = Loader::new(loader.limits).update(&both, 0.0);
        assert_eq!(started(&together), [50, 0, 1, 2, 3]);
    }

    /// It is cut from cubes that hold the slices beside it as well, and somebody waits for it. One
    /// large image is no long block, either.
    #[test]
    fn a_slice_of_small_cubes_is_no_long_block() {
        for (blocks, answers, urgency, rank) in [
            (4, 16, Urgency::Wanted, 1),
            (8, 16, Urgency::Wanted, LONG_RANK),
            (8, 16, Urgency::Slice, 1),
            (17, 16, Urgency::Slice, LONG_RANK),
            (17, 1, Urgency::Slice, 1),
        ] {
            let wish = Wish { line_bytes: blocks * BLOCK, answers, urgency, ..wish(0) };
            let start = loader(100, 100).update(&[wish], 0.0).start;
            assert_eq!(start[0].rank, rank, "{urgency:?}, {blocks} blocks in {answers} answers");
        }
    }

    /// Nothing takes the place of what comes next, unless that waits for a long block.
    #[test]
    fn a_slice_passes_nothing_that_waits_for_its_turn() {
        let slice = with(Urgency::Slice, [2]);
        let larger = Wish { line_bytes: 3 * BLOCK, ..wish(1) };
        let mut loader = loader(100, 100);
        assert_eq!(started(&loader.update(&wishes([50, 51]), 0.0)), [50, 51]);
        let all = [vec![larger], slice.clone(), wishes([50, 51])].concat();
        assert_eq!(started(&loader.update(&all, 1.0)), [0; 0]);
        // Without the first parts of the slice nobody needs its details.
        let mut loader = Loader::new(loader.limits);
        assert_eq!(started(&loader.update(&[long(50)], 0.0)), [50]);
        let all = [with(Urgency::Next, [1]), slice, vec![long(50)]].concat();
        assert_eq!(started(&loader.update(&all, 1.0)), [0; 0]);
    }

    #[test]
    fn a_view_that_plays_does_not_wait_for_a_long_block() {
        let mut loader = loader(100, 100);
        assert_eq!(started(&loader.update(&[long(50)], 0.0)), [50]);
        let steps = with(Urgency::Step, 0..9);
        let next = loader.update(&[vec![long(50), long(51)], steps].concat(), 1.0);
        assert_eq!(started(&next), [0, 1], "half of the window");
        // Also not for one that is cut from as many images, as volumes of a time series are.
        let mut loader = Loader::new(loader.limits);
        let step = |x: u32| Wish { urgency: Urgency::Step, ..long(x) };
        let all = [long(50), step(0), step(1)];
        assert_eq!(started(&loader.update(&all[..1], 0.0)), [50]);
        let next = loader.update(&all, 1.0);
        assert_eq!(started(&next), [0], "one step after the other");
        assert!(next.start[0].rank < LONG_RANK);
    }

    /// It takes nothing of the line until then, and that may be many seconds.
    #[test]
    fn a_slice_does_not_wait_for_what_the_server_has_yet_to_compute() {
        let large = |urgency, x| Wish { line_bytes: 2 * BLOCK, urgency, ..wish(x) };
        for is_computed in [false, true] {
            let first = Wish { is_computed, urgency: Urgency::First, ..wish(50) };
            let begin = |urgency| {
                let mut loader = loader(100, 100);
                assert_eq!(started(&loader.update(&[first], 0.0)), [50]);
                let wishes = [first, large(urgency, 0), large(urgency, 1)];
                started(&loader.update(&wishes, 1.0))
            };
            for urgency in [Urgency::Slice, Urgency::Step] {
                assert_eq!(begin(urgency).len(), usize::from(is_computed), "one of any size");
            }
            assert_eq!(begin(Urgency::Wanted), [0; 0], "a volume has something to show first");
        }
        // Details that it computes come one after the other, and keep the line busy.
        let details = wishes(0..9).into_iter().map(|wish| Wish { is_computed: true, ..wish });
        let details: Vec<_> = details.collect();
        let mut loader = loader(100, 100);
        assert_eq!(started(&loader.update(&details, 0.0)), [0, 1, 2, 3]);
        let all = [with(Urgency::Slice, [20]), details].concat();
        assert_eq!(started(&loader.update(&all, 1.0)), [0; 0]);
    }

    /// There may be more of it than requests, or than a portion.
    #[test]
    fn what_the_server_has_yet_to_compute_takes_no_request_from_others() {
        let computed = |urgency, x| Wish { is_computed: true, urgency, ..wish(x) };
        let large = |x| Wish { line_bytes: 9 * BLOCK, ..computed(Urgency::Beside, x) };
        let many: Vec<_> = (50..60).map(|x| computed(Urgency::Beside, x)).collect();
        let few = vec![large(50), large(51), computed(Urgency::Beside, 52)];
        for (jobs, first, begun) in [(4, &many, vec![50, 51, 52, 53]), (100, &few, vec![50])] {
            let begin = |other: Wish| {
                let all = [&first[..], &[other]].concat();
                started(&loader(jobs, 1000).update(&all, 0.0))
            };
            for urgency in [Urgency::First, Urgency::Slice, Urgency::Step] {
                assert_eq!(begin(Wish { urgency, ..wish(0) }), [&begun[..], &[0]].concat());
            }
            assert_eq!(begin(wish(0)), begun, "a volume has something to show first");
        }
        // What it has yet to compute as well waits for a request.
        let all = [&many[..], &[computed(Urgency::Slice, 0)]].concat();
        assert_eq!(started(&loader(4, 1000).update(&all, 0.0)), [50, 51, 52, 53]);
    }

    /// What the line brings meanwhile belongs to the slice. Its next request leaves a moment before
    /// the line would be idle.
    #[test]
    fn what_the_server_has_yet_to_compute_has_not_begun_to_come() {
        let mut loader = loader(100, 100);
        let id = loader.update(&wishes([90]), 0.0).start[0].id;
        loader.finished(id, 100.0);
        let first = Wish { is_computed: true, urgency: Urgency::First, ..wish(50) };
        loader.update(&[first], 100.0);
        let all = [vec![first], with(Urgency::Slice, 0..9)].concat();
        assert_eq!(started(&loader.update(&all, 900.0)), [0]);
        let waiting = loader.update(&all, 901.0);
        assert_eq!(started(&waiting), [0; 0], "nothing has come so far");
        let wake = waiting.wake.unwrap();
        assert!((960.0..980.0).contains(&wake), "{wake} ms");
        assert_eq!(started(&loader.update(&all, wake)), [1]);
    }

    #[test]
    fn a_long_block_begins_when_nothing_else_is_on_its_way() {
        let mut loader = loader(100, 100);
        let all = [with(Urgency::Slice, [0]), vec![long(50), wish(1)]].concat();
        let slice = loader.update(&all, 0.0);
        assert_eq!(started(&slice), [0], "nothing overtakes what has to wait");
        loader.finished(slice.start[0].id, 1.0);
        assert_eq!(started(&loader.update(&all[1..], 1.0)), [50]);
        // A slice may be cut from as many images.
        let cut = |x: u32| Wish { urgency: Urgency::Slice, line_bytes: 17 * BLOCK, ..long(x) };
        assert_eq!(started(&Loader::new(loader.limits).update(&[cut(0), cut(1)], 0.0)), [0]);
    }

    /// They cost nothing more, but take as long as the images do.
    #[test]
    fn blocks_of_the_same_images_are_long_as_well() {
        let piece = |x: u32| Wish { chunk: 7, ..long(x) };
        let changes = loader(100, 100).update(&[piece(0), piece(1)], 0.0);
        let ranks: Vec<_> = changes.start.iter().map(|job| job.rank).collect();
        assert_eq!(ranks, [LONG_RANK; 2]);
        // They leave requests to others, though.
        let mut loader = loader(8, 1000);
        assert_eq!(started(&loader.update(&[piece(0)], 0.0)), [0]);
        let all = [vec![piece(0), long(50)], (1..20).map(piece).collect()].concat();
        assert_eq!(started(&loader.update(&all, 1.0)), [1, 2, 3]);
    }

    /// The line has brought something for it. That does not make room for more of the slice.
    #[test]
    fn what_has_come_of_a_long_block_is_no_room_for_others() {
        let mut loader = loader(100, 100);
        let id = loader.update(&wishes([90]), 0.0).start[0].id;
        loader.finished(id, 100.0);
        loader.update(&[long(50)], 100.0);
        let all = [with(Urgency::Slice, 0..9), vec![long(50)]].concat();
        assert_eq!(started(&loader.update(&all, 101.0)), [0, 1, 2, 3]);
        for now in [200.0, 300.0, 400.0] {
            assert_eq!(started(&loader.update(&all, now)), [0; 0], "none of these has come");
        }
    }

    /// Somebody who goes on in the viewport with the least to load waits for no more than that.
    #[test]
    fn the_first_parts_of_other_viewports_come_in_portions() {
        let mut loader = loader(100, 1000);
        let all = [with(Urgency::First, 0..2), with(Urgency::Beside, 2..99)].concat();
        let changes = loader.update(&all, 0.0);
        assert_eq!(started(&changes), (0..16).collect::<Vec<_>>(), "four windows");
        let click = [with(Urgency::First, 200..202), all[2..].to_vec()].concat();
        assert_eq!(started(&loader.update(&click, 1.0)), [200, 201]);
        // One may be larger, even if it shares the line with details.
        let large = |x| Wish { urgency: Urgency::Beside, line_bytes: 99 * BLOCK, ..wish(x) };
        let mut loader = Loader::new(loader.limits);
        assert_eq!(started(&loader.update(&wishes([1, 2]), 0.0)), [1, 2]);
        let all = [large(300), large(301), wish(1), wish(2)];
        assert_eq!(started(&loader.update(&all, 1.0)), [300]);
    }

    #[test]
    fn the_first_parts_do_not_wait_for_each_other() {
        let first = with(Urgency::First, 0..9);
        assert_eq!(started(&loader(100, 7).update(&first, 0.0)), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(started(&loader(8, 100).update(&first, 0.0)), [0, 1, 2, 3, 4, 5, 6, 7]);
        // Those of the next moment do, or both would be late.
        let mut loader = loader(100, 100);
        let next = with(Urgency::Next, 10..19);
        let jobs = loader.update(&[first, next.clone()].concat(), 0.0);
        assert_eq!(started(&jobs), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        for job in &jobs.start[..7] {
            loader.finished(job.id, 1.0);
        }
        let both = [with(Urgency::First, 7..9), next].concat();
        assert_eq!(started(&loader.update(&both, 1.0)), [0; 0]);
        loader.finished(jobs.start[7].id, 1.0);
        assert_eq!(started(&loader.update(&both[1..], 1.0)), [10]);
    }

    #[test]
    fn unwanted_requests_are_cancelled_after_a_moment() {
        let mut loader = loader(4, 100);
        let id = loader.update(&wishes([1]), 0.0).start[0].id;
        assert!(loader.update(&[], 10.0).cancel.is_empty());
        let changes = loader.update(&[], 900.0);
        assert_eq!((changes.cancel.len(), changes.wake), (0, Some(10.0 + PATIENCE_MS)));
        // Wanted again in time: nothing happens.
        loader.update(&wishes([1]), 1000.0);
        loader.update(&[], 1050.0);
        assert!(loader.update(&[], 2000.0).cancel.is_empty());
        assert_eq!(loader.update(&[], 2050.0).cancel, [id]);
        assert_eq!(started(&loader.update(&wishes([1]), 2100.0)), [1]);
    }

    /// Whoever sleeps until then would otherwise be told at once to wake up again, without end.
    #[test]
    fn what_is_due_is_done_at_the_time_that_was_named() {
        for start in (0..400).map(|tick| f64::from(tick) * 100.1) {
            for wanted in [wishes([]), wishes([1])] {
                let mut loader = loader(4, 100);
                loader.update(&wishes([1]), start);
                let (mut now, mut changes) = (start, loader.update(&wanted, start));
                while changes.cancel.is_empty() {
                    let wake = changes.wake.unwrap();
                    assert!(wake > now, "{wake} at {now} ms");
                    now = wake;
                    changes = loader.update(&wanted, now);
                }
            }
        }
    }

    #[test]
    fn a_block_that_fails_is_tried_again_with_growing_pauses() {
        let mut loader = loader(4, 100);
        let mut now = 0.0;
        for pause in [500.0, 1000.0, 2000.0] {
            let id = loader.update(&wishes([1]), now).start[0].id;
            loader.failed(id, Failure::Server, now);
            let others = loader.update(&wishes([1, 2]), now);
            assert_eq!(started(&others), [2]);
            loader.finished(others.start[0].id, now);
            assert_eq!(loader.update(&wishes([1]), now).wake, Some(now + pause));
            now += pause;
        }
        let id = loader.update(&wishes([1]), now).start[0].id;
        assert_eq!(loader.problem(&wishes([1])), Some(Failure::Server));
        loader.failed(id, Failure::Server, now);
        assert!(loader.has_given_up(&wish(1).block()));
        assert_eq!(started(&loader.update(&wishes([1]), now + 1e9)), [0; 0]);
        loader.retry();
        assert_eq!(started(&loader.update(&wishes([1]), now)), [1]);
    }

    #[test]
    fn damaged_blocks_do_not_keep_others_from_loading() {
        let mut loader = loader(1, 100);
        let id = loader.update(&wishes([1, 2]), 0.0).start[0].id;
        loader.failed(id, Failure::Damaged, 0.0);
        assert_eq!(started(&loader.update(&wishes([1, 2]), 1.0)), [2]);
        assert_eq!(loader.problem(&wishes([2])), None, "nobody looks at it");
    }

    #[test]
    fn without_a_connection_everything_waits_and_goes_on_by_itself() {
        let mut loader = loader(3, 100);
        let mut now = 0.0;
        for pause in [1000.0, 2000.0, 4000.0, 5000.0, 5000.0] {
            let jobs = loader.update(&wishes(0..9), now).start;
            assert_eq!(jobs.len(), 3);
            for job in jobs {
                loader.failed(job.id, Failure::Offline, now + 1.0);
            }
            let waiting = loader.update(&wishes(0..9), now + 2.0);
            assert_eq!((started(&waiting), waiting.wake), (vec![], Some(now + 1.0 + pause)));
            // One that is lost among many is back after the first pause.
            let problem = (pause > 1000.0).then_some(Failure::Offline);
            assert_eq!(loader.problem(&wishes(0..9)), problem);
            for urgency in [Urgency::Step, Urgency::Ahead] {
                assert_eq!(loader.problem(&with(urgency, 0..9)), None, "nobody misses these");
            }
            assert!(!loader.has_given_up(&wish(0).block()));
            now += 1.0 + pause;
        }
        let jobs = loader.update(&wishes(0..9), now).start;
        loader.finished(jobs[0].id, now);
        assert_eq!(loader.problem(&wishes(0..9)), None);
    }

    /// Nobody waits for anything any more. Whoever does so later is told nothing that is old.
    #[test]
    fn a_lost_connection_is_forgotten_when_there_is_nothing_to_ask_for() {
        let mut loader = loader(3, 100);
        let mut now = 0.0;
        for _ in 0..3 {
            let job = loader.update(&wishes([1]), now).start[0].id;
            loader.failed(job, Failure::Offline, now);
            now = loader.update(&wishes([1]), now).wake.unwrap();
        }
        assert_eq!(loader.update(&[], now).wake, None);
        assert_eq!(started(&loader.update(&wishes([2]), 1e6)), [2]);
        assert_eq!(loader.problem(&wishes([2])), None);
    }

    /// Some of what is asked for after a pause was in the browser. The others get no answer.
    #[test]
    fn what_the_browser_had_kept_is_no_sign_of_the_server() {
        let offline = |answers: &[Sent]| {
            let mut loader = loader(9, 100);
            let mut now = 0.0;
            let mut pauses = Vec::new();
            for x in 0..4 {
                let jobs = loader.update(&wishes([0, 10 + x, 20 + x]), now).start;
                for (job, sent) in jobs[1..].iter().zip(answers) {
                    loader.sent(job.id, *sent);
                    loader.finished(job.id, now + 1.0);
                }
                loader.failed(jobs[0].id, Failure::Offline, now + 2.0);
                let next = loader.update(&wishes([0]), now + 2.0).wake.unwrap();
                pauses.push(next - now - 2.0);
                now = next;
            }
            (pauses, loader.problem(&wishes([0])))
        };
        let kept = Sent { bytes: 0, after_ms: None };
        let growing = (vec![1000.0, 2000.0, 4000.0, 5000.0], Some(Failure::Offline));
        assert_eq!(offline(&[kept, kept]), growing);
        // Also what the file does not have is an answer.
        for answer in [Sent { bytes: 0, after_ms: Some(9.0) }, Sent { bytes: 9, after_ms: None }] {
            assert_eq!(offline(&[kept, answer]), (vec![1000.0; 4], None));
        }
    }

    /// After a few tries nothing is asked for any more, so nobody shall wait for a connection.
    #[test]
    fn a_server_that_is_back_and_cannot_help_is_no_lost_connection() {
        for failure in [Failure::Server, Failure::Damaged] {
            let mut loader = loader(1, 100);
            let mut now = 0.0;
            let mut problems = Vec::new();
            for failure in [Failure::Offline, Failure::Offline, failure] {
                let jobs = loader.update(&wishes([0]), now).start;
                loader.failed(jobs[0].id, failure, now);
                problems.push(loader.problem(&wishes([0])));
                now += 10_000.0;
            }
            assert_eq!(problems, [None, Some(Failure::Offline), Some(failure)]);
        }
        // What was on its way when it happened says nothing.
        for (halt, wake) in [(Failure::Offline, Some(1000.0)), (Failure::SignedOut, None)] {
            let mut loader = loader(2, 100);
            let jobs = loader.update(&wishes([0, 1]), 0.0).start;
            loader.failed(jobs[0].id, halt, 0.0);
            loader.failed(jobs[1].id, Failure::Server, 9.0);
            let changes = loader.update(&wishes([0, 1]), 9.0);
            assert_eq!((changes.start.len(), changes.wake), (0, wake), "{halt:?}");
        }
    }

    #[test]
    fn a_lost_connection_is_a_worse_problem_than_a_damaged_block() {
        let mut loader = loader(3, 100);
        let jobs = loader.update(&wishes([1, 2]), 0.0).start;
        loader.failed(jobs[0].id, Failure::Damaged, 0.0);
        loader.failed(jobs[1].id, Failure::Offline, 0.0);
        assert_eq!(loader.problem(&wishes([1, 2])), Some(Failure::Damaged));
        let again = loader.update(&wishes([1, 2]), 1000.0).start;
        loader.failed(again[0].id, Failure::Offline, 1000.0);
        assert_eq!(loader.problem(&wishes([1, 2])), Some(Failure::Offline));
    }

    #[test]
    fn after_signing_out_nothing_more_is_requested() {
        let mut loader = loader(2, 100);
        let jobs = loader.update(&wishes(0..9), 0.0).start;
        loader.failed(jobs[0].id, Failure::SignedOut, 1.0);
        loader.failed(jobs[1].id, Failure::Offline, 2.0);
        assert_eq!(started(&loader.update(&wishes(0..9), 1e6)), [0; 0]);
        assert_eq!(loader.problem(&[]), Some(Failure::SignedOut));
        assert!(loader.has_given_up(&wish(5).block()));
        loader.retry();
        assert_eq!(started(&loader.update(&wishes(0..9), 1e6)), [0, 1]);
    }

    /// A decoder goes through a long recording for a minute, and says so now and then.
    #[test]
    fn a_request_may_take_long_if_somebody_works_on_it() {
        let mut loader = loader(1, 100);
        assert_eq!(loader.update(&wishes([1]), 0.0).start.len(), 1);
        for now in (0..60).map(|second| 1000.0 * f64::from(second)) {
            if now % 5000.0 == 0.0 {
                loader.alive(now);
            }
            assert_eq!(loader.update(&wishes([1]), now).cancel.len(), 0, "{now}");
        }
        // It has said nothing after 55 seconds.
        let end = 55_000.0 + 1.5 * ANSWER_MS;
        assert_eq!(loader.update(&wishes([1]), end).cancel.len(), 1);
    }

    #[test]
    fn a_request_without_an_answer_has_failed() {
        let mut loader = loader(1, 100);
        let first = loader.update(&wishes([1]), 0.0);
        let (mut now, mut changes) = (0.0, Changes::default());
        while changes.cancel.is_empty() && now < 3.0 * ANSWER_MS {
            changes = loader.update(&wishes([1]), now);
            now = changes.wake.unwrap();
        }
        assert_eq!(changes.cancel, [first.start[0].id]);
        let end = now - BACKOFF_MS;
        assert!((ANSWER_MS..2.0 * ANSWER_MS).contains(&end), "{end}");
    }

    /// A large chunk takes minutes on a slow line. It must not be asked for again and again, also
    /// if everything before it was in a cache.
    #[test]
    fn a_slow_answer_is_not_a_missing_one() {
        const LARGE: u64 = 12 << 20;
        for (count, cached) in [(1, 0), (4, 0), (4, CACHED)] {
            let mut loader = loader(4, 1000);
            loader.cached = cached;
            // Somebody walks out of the office: the line was fast, so there is room for several.
            loader.meter.is_busy(0.0, 0.0);
            loader.meter.arrived(Sent { bytes: 1 << 30, after_ms: None }, 1000.0);
            let all: Vec<_> = (0..count).map(|x| Wish { bytes: LARGE, ..wish(x) }).collect();
            let start = 1000.0;
            let jobs = loader.update(&all, start).start;
            assert_eq!(jobs.len(), all.len());
            // Now it is a megabit per second, which all of them share.
            let end = start + num::count(jobs.len() as u64 * LARGE) / 125.0;
            let mut now = start;
            while now < end {
                assert_eq!(loader.update(&all, now).cancel, [], "after {now} of {end} ms");
                now += 1000.0;
            }
            // The first of them does not end the patience with the others.
            for job in &jobs {
                loader.finished(job.id, end);
                assert_eq!(loader.update(&all, end).cancel, []);
            }
        }
    }

    /// Nothing is copied while nobody looks at the page. The answers wait.
    #[test]
    fn after_a_pause_the_first_block_vouches_for_the_others() {
        let mut loader = loader(4, 100);
        let jobs = loader.update(&wishes([1, 2, 3]), 0.0).start;
        let hour = 3_600_000.0;
        loader.finished(jobs[0].id, hour);
        assert_eq!(loader.update(&wishes([2, 3]), hour).cancel, []);
        assert_eq!(loader.problem(&wishes([2, 3])), None);
        assert_eq!(loader.active(), 2);
    }

    /// How many blocks are on their way after a while, on a line that brings `most` of them per
    /// millisecond, from a server whose answers begin after `trip`. Some are in a cache.
    fn on_their_way(trip: f64, most: f64, is_cached: impl Fn(u32) -> bool) -> f64 {
        let mut loader = loader(1000, 1000);
        let mut open: Vec<(f64, u32, JobId)> = Vec::new();
        let (mut free_at, mut now, mut next) = (0.0_f64, 0.0, 0);
        while now < 5000.0 + 10.0 * trip {
            let asked = open.iter().map(|(_, x, _)| *x).chain(next..next + 400);
            for job in loader.update(&wishes(asked), now).start {
                let x = job.request.key.coord[0];
                next = x + 1;
                let mut at = now + 3.0;
                if !is_cached(x) {
                    free_at = free_at.max(now + trip) + 1.0 / most;
                    at = free_at;
                }
                open.push((at, x, job.id));
            }
            now += 5.0;
            for (_, x, id) in open.extract_if(.., |(at, ..)| *at <= now) {
                let bytes = if is_cached(x) { 0 } else { BLOCK };
                loader.sent(id, Sent { bytes, after_ms: (bytes > 0).then_some(trip) });
                loader.finished(id, now);
            }
        }
        num::count(loader.active() as u64)
    }

    #[test]
    fn a_line_to_a_distant_server_is_kept_full() {
        for trip in [5.0, 50.0, 200.0, 300.0, 600.0] {
            for most in [0.02, 0.2] {
                let (count, full) = (on_their_way(trip, most, |_| false), trip * most);
                assert!(count >= full.max(4.0), "{count} of {full} blocks, {trip} ms");
                let waiting = (count - full) / most;
                assert!(waiting <= WINDOW_MS * 1.2 + 4.0 / most, "{waiting} ms more, {trip} ms");
            }
        }
        // Somebody opens a file again: the first of it, and later some, is in the cache.
        let count = on_their_way(300.0, 0.2, |x| x < 8 || x % 3 == 0);
        assert!(count >= 60.0, "{count} blocks");
    }

    #[test]
    fn the_next_moment_waits_until_those_before_it_are_nearly_there() {
        let mut loader = loader(10, 1000);
        let jobs = loader.update(&with(Urgency::First, 0..3), 0.0).start;
        let mut all = with(Urgency::First, 0..3);
        all.extend(with(Urgency::Next, 3..9));
        all.extend(with(Urgency::Ahead, 9..12));
        assert_eq!(started(&loader.update(&all, 1.0)), [0; 0], "half of the window is taken");
        loader.finished(jobs[0].id, 2.0);
        loader.finished(jobs[1].id, 2.0);
        assert_eq!(started(&loader.update(&all[2..], 2.0)), [3], "nothing takes its place");
    }

    /// Whoever goes on finds the next slice there, although nothing has shown yet that they will.
    #[test]
    fn guesses_share_the_line_with_more_detail() {
        let mut loader = loader(100, 100);
        let first = loader.update(&with(Urgency::Finer, 0..9), 0.0);
        assert_eq!(started(&first), [0, 1, 2, 3], "it may fill the line");
        let next = first.start.iter().zip(1..).flat_map(|(job, done)| {
            loader.finished(job.id, 1.0);
            let both = [with(Urgency::Guess, 20..29), with(Urgency::Finer, done..9)].concat();
            started(&loader.update(&both, 1.0))
        });
        assert_eq!(next.collect::<Vec<_>>(), [20, 21, 4, 5]);
    }

    /// Somebody opens a file again.
    #[test]
    fn more_detail_comes_from_a_cache_as_quickly_as_the_rest() {
        let count = |urgency| {
            let mut loader = loader(24, 1000);
            loader.cached = CACHED;
            let large = |x| Wish { bytes: WINDOW_BYTES, urgency, ..wish(x) };
            loader.update(&(0..30).map(large).collect::<Vec<_>>(), 0.0).start.len()
        };
        assert_eq!([Urgency::Wanted, Urgency::Finer, Urgency::Ahead].map(count), [6, 6, 1]);
    }

    #[test]
    fn nobody_waits_for_guesses_for_more_detail_or_for_what_has_failed() {
        let mut loader = loader(100, 100);
        let every = [
            Urgency::First,
            Urgency::Beside,
            Urgency::Next,
            Urgency::Slice,
            Urgency::Wanted,
            Urgency::Passing,
            Urgency::Step,
            Urgency::Ahead,
            Urgency::Guess,
            Urgency::Finer,
        ];
        let is_awaited =
            |loader: &Loader| every.map(|urgency| loader.is_awaited(&Wish { urgency, ..wish(0) }));
        let expected = every.map(|urgency| !matches!(urgency, Urgency::Guess | Urgency::Finer));
        assert_eq!(is_awaited(&loader), expected);
        let job = loader.update(&wishes(0..1), 0.0).start[0];
        loader.failed(job.id, Failure::Server, 1.0);
        assert_eq!(is_awaited(&loader), [false; 10], "it is tried again later");
    }

    #[test]
    fn more_detail_is_cancelled_with_its_wish() {
        let mut loader = loader(100, 100);
        let both = [with(Urgency::Guess, 0..1), with(Urgency::Finer, 1..3)].concat();
        let jobs = loader.update(&both, 0.0).start;
        let changes = loader.update(&wishes(5..6), 1.0);
        assert_eq!(changes.cancel, [jobs[1].id, jobs[2].id], "a guess goes on for a moment");
        assert_eq!(started(&changes), [5]);
    }

    proptest! {
        /// Whatever the order of events, limits hold and every wish ends up loaded.
        #[test]
        fn every_wish_is_served(
            blocks in prop::collection::btree_set(0_u32..40, 1..30),
            outcomes in prop::collection::vec(0_u8..7, 400),
        ) {
            let mut loader = loader(3, 2);
            let mut open: Vec<u32> = blocks.into_iter().collect();
            let mut running: Vec<Job> = Vec::new();
            let mut outcomes = outcomes.into_iter();
            let mut now = 0.0;
            while !open.is_empty() {
                let changes = loader.update(&wishes(open.iter().copied()), now);
                running.retain(|job| !changes.cancel.contains(&job.id));
                running.extend(changes.start);
                prop_assert!(running.len() <= 2, "there is room for two");
                let Some(outcome) = outcomes.next() else { break };
                now += 700.0;
                if running.is_empty() {
                    continue;
                }
                let job = running.remove(usize::from(outcome) % running.len());
                match outcome {
                    4 => loader.failed(job.id, Failure::Server, now),
                    5 => loader.failed(job.id, Failure::Offline, now),
                    _ => loader.finished(job.id, now),
                }
                if outcome != 5 && (outcome != 4 || loader.has_given_up(&(job.request.brick, job.request.key))) {
                    open.retain(|&x| x != job.request.key.coord[0]);
                }
            }
            prop_assert!(open.is_empty(), "{open:?} never loaded");
        }
    }
}
