//! Turns requests into fetches, and fetched bytes into answers.
//!
//! The reader is a state machine. It never waits and never fetches: [`Reader::poll`] says
//! what to do next, and the caller reports back with [`Reader::fetched`].
//!
//! Every request has a rank. What to fetch and what to decode next is always what the first
//! request in the order of ranks is waiting for, so a small urgent request never waits for
//! a large one that came before it. What can wait has little on its way at a time, so that it
//! does not share the line with the others for long.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    ops::Range,
    rc::Rc,
};

use lens_core::{Axis, BlockRequest, Failure, SourceInfo, Window, glam::UVec3, num};

use crate::{
    block::Builder,
    cache::Cache,
    chunk::{Bytes, Chunk, Samples, Stored, Within},
    codec::{Blocks, DecodeError, Decoder, Start, Table},
    container,
    contrast::{Extent, Survey, overview},
    dataset::{Dataset, LevelArray},
    fetch::{ByteRange, Fetch, FetchId, Fetched, Part, Pending, Purpose, Run},
    goal::{Answer, Distribution, Goal, ReadError},
    grid::{ChunkId, Grid, ObjectId, ShardIndex, most_stored},
    kept::Kept,
    otsu::Comparison,
    probe::Probe,
    samples,
    zarr::Division,
};

/// What to do next.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Fetch this and report back.
    Fetch(Fetch),
    /// This fetch is no longer needed. Do not report back.
    Abort(FetchId),
    /// A request is answered.
    Done {
        /// The number that the caller gave the request.
        job: u64,
        /// The answer.
        answer: Answer,
    },
    /// A request has failed.
    Failed {
        /// The number that the caller gave the request.
        job: u64,
        /// The reason.
        error: ReadError,
    },
}

/// The result of [`Reader::poll`].
#[derive(Clone, Debug, PartialEq)]
pub enum Progress {
    /// Something for the caller to do. Poll again after it.
    Event(Event),
    /// Some work was done and there is more. Poll again soon.
    Working,
    /// Nothing happens until the caller reports or asks for something.
    Idle,
}

/// What the reader may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReaderLimits {
    /// Memory for chunks that may be needed again.
    pub cache_bytes: usize,
    /// Fetches at the same time.
    pub fetches: usize,
}

/// Neighbouring chunks are fetched together up to this size.
const MERGED: u64 = 4 << 20;
/// Unused bytes that are fetched along rather than making two requests.
const GAP: u64 = 32 << 10;
/// How urgent a glance is among the blocks that are asked for (`Job::rank` in `lens-plan`): as
/// urgent as the first ones, because nothing can be shown without a window.
const GLANCE_RANK: u8 = 0;
/// How urgent a full look and a histogram are. What somebody waits for comes first. Blocks that
/// need the line for long are no more urgent than this.
const LOOK_RANK: u8 = 2;
/// Fetches at the same time while only such a look is waiting for the next one. Every one of
/// them takes a share of the line from what other readers fetch for the picture.
const FETCHES_FOR_A_LOOK: usize = 4;
/// Blocks of this rank or a higher number can wait. They have no more on their way than arrives
/// until the next answer can begin, and in this time. Everything else would share the line with
/// what somebody waits for.
const PATIENT_RANK: u8 = 2;
const WAIT_MS: f64 = 250.0;
/// As long as no answer has told how much that is.
const FIRST_WINDOW: u64 = 4 << 20;
/// Memory for indexes. The largest one that `zarr.rs` allows has room: without it, every
/// request for a chunk of its shard would fetch 16 MiB again.
const INDEX_BYTES: usize = 17 << 20;

type Indexes = Cache<ObjectId, Index>;

/// Where the chunks of an object are.
#[derive(Clone, Debug)]
enum Index {
    /// There is no such object. Its chunks consist of the fill value.
    Absent,
    Shard(Rc<ShardIndex>),
    Container(Rc<Table>),
}

/// A chunk that is on its way.
#[derive(Debug, Default)]
struct Coming {
    /// What brings it, or says where it is. Usually that is one fetch.
    fetches: Vec<FetchId>,
    /// What has arrived of it, if it is a piece of a container.
    piece: Option<Piece>,
}

/// A piece of a container whose blocks are on their way.
#[derive(Debug)]
struct Piece {
    table: Rc<Table>,
    blocks: Blocks,
    parts: Vec<Option<Bytes>>,
}

/// A container that is on its way as a whole.
#[derive(Clone, Copy, Debug)]
struct Whole {
    id: FetchId,
    /// The rank of the most urgent request that wants all of it.
    rank: u8,
}

#[derive(Debug)]
struct Task {
    job: u64,
    rank: u8,
    /// Chunks that have not been used yet.
    missing: BTreeSet<ChunkId>,
    goal: Goal,
}

/// Reads one data set.
#[derive(Debug)]
pub struct Reader {
    dataset: Dataset,
    /// One for each array.
    grids: Vec<Grid>,
    /// Plain bytes in the blocks of the containers of each array: what the settings say, until
    /// a table has told. All chunks of an array were written in the same way.
    blocks: Vec<u64>,
    /// For each array the sample that stands for what was not stored, little-endian.
    fills: Vec<Vec<u8>>,
    limits: ReaderLimits,
    /// How far apart the parts of a fetch may be: [`GAP`], but tests have smaller files.
    gap: u64,
    /// What has come over the line in answers that are complete, decoded,
    came: u64,
    /// and how much may be on its way for what can wait. Never nothing.
    window: u64,
    /// The most urgent first.
    tasks: Vec<Task>,
    next: u64,
    /// Fetches the caller has been told about.
    pending: BTreeMap<FetchId, Pending>,
    /// Fetches that wait for their turn.
    queue: BTreeMap<FetchId, (Fetch, Pending)>,
    /// Chunks that wait for fetches. A chunk that a task misses is always here or has arrived.
    loading: BTreeMap<ChunkId, Coming>,
    /// Fetches that bring an index, or a whole container.
    loading_index: BTreeMap<ObjectId, FetchId>,
    loading_whole: BTreeMap<ObjectId, Whole>,
    /// Chunks that wait to be decoded.
    arrived: BTreeMap<ChunkId, Stored>,
    /// Objects of which something was no good. A browser keeps an answer for days, whatever is
    /// in it, so nothing more of them may come from its cache.
    doubted: BTreeSet<ObjectId>,
    decoder: Decoder,
    /// The last blocks that held more than one piece, stored and plain. If blocks are larger
    /// than expected, the next piece is often in the same ones.
    last: Option<[Bytes; 2]>,
    kept: Kept,
    indexes: Indexes,
    events: VecDeque<Event>,
}

impl Reader {
    /// A reader for a data set.
    #[must_use]
    pub fn new(dataset: Dataset, limits: ReaderLimits) -> Self {
        let grids = (0..).zip(&dataset.arrays);
        let grids = grids.map(|(number, array)| Grid::new(number, dataset.level(number), array));
        let fills = dataset.arrays.iter().map(|array| {
            let meta = &array.meta;
            let mut fill = meta.fill.get(..meta.data_type.size()).unwrap_or_default().to_vec();
            if meta.big_endian {
                fill.reverse();
            }
            fill
        });
        let blocks = dataset.arrays.iter().map(|array| array.meta.block.unwrap_or_default());
        Self {
            fills: fills.collect(),
            blocks: blocks.collect(),
            grids: grids.collect(),
            dataset,
            limits,
            gap: GAP,
            came: 0,
            window: FIRST_WINDOW,
            tasks: Vec::new(),
            next: 0,
            pending: BTreeMap::new(),
            queue: BTreeMap::new(),
            loading: BTreeMap::new(),
            loading_index: BTreeMap::new(),
            loading_whole: BTreeMap::new(),
            arrived: BTreeMap::new(),
            doubted: BTreeSet::new(),
            decoder: Decoder::default(),
            last: None,
            kept: Kept::new(limits.cache_bytes),
            indexes: Cache::new(INDEX_BYTES),
            events: VecDeque::new(),
        }
    }

    /// The data set.
    #[must_use]
    pub fn dataset(&self) -> &Dataset {
        &self.dataset
    }

    fn info(&self) -> &SourceInfo {
        self.dataset.info()
    }

    /// Asks for a block. `job` names the request in the answer. Requests are served by
    /// `rank`, from 0 up, and those of the same rank in the order in which they were made.
    pub fn read(&mut self, job: u64, rank: u8, request: BlockRequest) {
        let number = self.dataset.array(request.key.level, request.brick.normal());
        let started = self.dataset.arrays.get(number).zip(self.grids.get(number));
        let started = started.and_then(|(array, grid)| {
            let builder = Builder::new(self.info(), grid, array.meta.data_type, request)?;
            let chunks = grid.chunks(builder.region()).into_iter().collect();
            Some((chunks, Goal::Block(builder)))
        });
        self.start(job, rank, started);
    }

    /// Asks for the stored values of one sample of level 0 in several channels. They come out of
    /// what slices across this axis are cut from. Somebody is waiting for them, so nothing is more
    /// urgent.
    pub fn probe(
        &mut self,
        job: u64,
        time: u32,
        index: UVec3,
        across: Option<Axis>,
        channels: &[u32],
    ) {
        let grid = self.grids.get(self.dataset.array(0, across));
        let started = grid.and_then(|grid| Probe::new(self.info(), grid, time, index, channels));
        self.start(job, 0, started.map(|(chunks, probe)| (chunks, Goal::Values(probe))));
    }

    /// Asks for a display window for one channel, for all its time points and slices.
    ///
    /// There is none for labels and photographs, for data without any difference, and for chunks
    /// that are too large to be read only for this.
    pub fn contrast(&mut self, job: u64, channel: u32, extent: Extent) {
        let rank = match extent {
            // Somebody waits for it.
            Extent::Glance | Extent::GlanceAt(_) | Extent::Sight(_) => GLANCE_RANK,
            Extent::Full => LOOK_RANK,
        };
        let there = self.dataset.times_there;
        self.look_at(job, rank, channel, Answer::Contrast(None), |info, grids| {
            let (chunks, survey) = Survey::new(info, grids, channel, extent, there)?;
            Some((chunks, Goal::Contrast(Box::new(survey))))
        });
    }

    /// Asks for a histogram of one channel with this many bins, in physical units. It counts
    /// the samples that a full [`Self::contrast`] looks at first. `range` is what it shows, or
    /// `None` for all values that are found. There is none where there is no window.
    pub fn measure(&mut self, job: u64, channel: u32, bins: usize, range: Option<Window>) {
        self.look_at(job, LOOK_RANK, channel, Answer::Histogram(None), |info, grids| {
            let (chunks, look) = overview(info, grids, channel, Extent::Full, u32::MAX)?;
            Some((chunks, Goal::Histogram(Distribution { channel, look, bins, range })))
        });
    }

    /// Asks for the threshold that divides the samples of a channel best in two, at one time point.
    ///
    /// There is none for labels and photographs, for a channel without any value, and for chunks
    /// that are too large to be read only for this.
    pub fn otsu(&mut self, job: u64, time: u32, channel: u32) {
        let finest = self.dataset.arrays.first().map(|level| level.meta.data_type);
        let Some(data_type) = finest.filter(|_| time < self.info().times) else {
            return self.start(job, LOOK_RANK, None);
        };
        self.look_at(job, LOOK_RANK, channel, Answer::Otsu(None), |_, grids| {
            let (chunks, comparison) = Comparison::new(grids.first()?, data_type, time, channel)?;
            Some((chunks, Goal::Otsu(comparison)))
        });
    }

    /// Begins to look at the samples of a channel, or answers at once that there is `nothing`
    /// to look at.
    fn look_at(
        &mut self,
        job: u64,
        rank: u8,
        channel: u32,
        nothing: Answer,
        begin: impl FnOnce(&SourceInfo, &[Grid]) -> Option<(BTreeSet<ChunkId>, Goal)>,
    ) {
        if channel as usize >= self.info().channels.len() {
            return self.start(job, rank, None);
        }
        let started =
            if self.info().has_windows() { begin(self.info(), &self.grids) } else { None };
        match started {
            Some(started) => self.start(job, rank, Some(started)),
            None => self.events.push_back(Event::Done { job, answer: nothing }),
        }
    }

    /// Begins with a request and the chunks it needs. `None` if it makes no sense.
    fn start(&mut self, job: u64, rank: u8, task: Option<(BTreeSet<ChunkId>, Goal)>) {
        let Some((missing, goal)) = task else {
            self.events.push_back(Event::Failed { job, error: ReadError::Outside });
            return;
        };
        let wanted: Vec<ChunkId> = missing.iter().copied().collect();
        let at = self.tasks.partition_point(|task| task.rank <= rank);
        self.tasks.insert(at, Task { job, rank, missing, goal });
        self.supply(rank, &wanted);
        self.finish_tasks();
    }

    /// Withdraws a request. It is not answered any more.
    pub fn cancel(&mut self, job: u64) {
        self.tasks.retain(|task| task.job != job);
        self.events.retain(|event| {
            !matches!(event, Event::Done { job: j, .. } | Event::Failed { job: j, .. } if *j == job)
        });
        self.drop_unwanted();
    }

    /// Gives every chunk to the tasks that miss it if it is in memory, and asks for it if
    /// it is not. `rank` is that of the request that wants them.
    fn supply(&mut self, rank: u8, wanted: &[ChunkId]) {
        let mut to_fetch: BTreeMap<ObjectId, Vec<(ChunkId, usize)>> = BTreeMap::new();
        for &chunk in wanted {
            let Some(grid) = self.grids.get(chunk.array as usize) else { continue };
            let (object, place) = grid.object(chunk);
            let is_coming = self.loading.get(&chunk).is_some_and(|coming| {
                // Somebody in a hurry may not want to wait for a whole container.
                let whole = self.loading_whole.get(&object);
                whole.is_none_or(|whole| !coming.fetches.contains(&whole.id))
            });
            if is_coming || self.arrived.contains_key(&chunk) {
                continue;
            }
            if let Some(content) = self.kept.ready(chunk) {
                self.deliver(chunk, &content);
            } else if let Some(stored) = self.kept.stored(chunk) {
                self.arrived.insert(chunk, stored);
            } else {
                to_fetch.entry(object).or_default().push((chunk, place));
            }
        }
        for (object, chunks) in to_fetch {
            self.request(object, rank, &chunks);
        }
    }

    fn level(&self, object: ObjectId) -> Option<(&LevelArray, &Grid)> {
        let number = object.array as usize;
        self.dataset.arrays.get(number).zip(self.grids.get(number))
    }

    /// Asks for chunks of one object. Each comes with its place in there.
    fn request(&mut self, object: ObjectId, rank: u8, chunks: &[(ChunkId, usize)]) {
        let Some((array, grid)) = self.level(object) else { return };
        let path: Rc<str> = grid.path(array, object).into();
        let range = match &array.meta.division {
            Division::None => {
                let most = grid.most_stored();
                for &(chunk, _) in chunks {
                    let part = Part { chunk, number: 0, place: None };
                    self.enqueue(object, path.clone(), None, most, Purpose::Parts(vec![part]));
                }
                return;
            }
            Division::Shard(shard) => {
                let length = ShardIndex::bytes(shard, grid.chunks_per_object()) as u64;
                match shard.index_at_end {
                    true => ByteRange::Last { length },
                    false => ByteRange::From { offset: 0, length },
                }
            }
            Division::Container(_) => {
                let block = self.blocks.get(object.array as usize).copied().unwrap_or_default();
                let is_most = chunks.len() * 2 >= grid.chunks_in(object).count();
                let whole = self.loading_whole.get(&object);
                if is_most
                    || whole.is_some_and(|whole| whole.rank <= rank)
                    || !container::can_be_cut(block, grid.chunk_bytes)
                {
                    return self.request_whole(object, path, rank, chunks);
                }
                ByteRange::First { most: container::table_bytes(&array.meta, block) }
            }
        };
        if let Some(index) = self.indexes.get(&object) {
            return self.request_parts(object, &path, &index, chunks);
        }
        // The chunks follow once the index is there.
        let id = self.loading_index.get(&object).copied().unwrap_or_else(|| {
            let (ByteRange::First { most: length }
            | ByteRange::From { length, .. }
            | ByteRange::Last { length }) = range;
            let id = self.enqueue(object, path, Some(range), length, Purpose::Index(object));
            self.loading_index.insert(object, id);
            id
        });
        self.await_fetch(id, chunks);
    }

    /// Asks for a container as a whole, for the sake of some of its pieces.
    fn request_whole(
        &mut self,
        object: ObjectId,
        path: Rc<str>,
        rank: u8,
        chunks: &[(ChunkId, usize)],
    ) {
        let id = match self.loading_whole.get_mut(&object) {
            Some(whole) => {
                whole.rank = whole.rank.min(rank);
                whole.id
            }
            None => {
                let bytes = self.level(object).map_or(0, |(array, _)| array.meta.object_bytes());
                let purpose = Purpose::Container(object);
                let id = self.enqueue(object, path, None, most_stored(bytes), purpose);
                self.loading_whole.insert(object, Whole { id, rank });
                id
            }
        };
        self.await_fetch(id, chunks);
    }

    /// Takes note that chunks come with a fetch, or after it.
    fn await_fetch(&mut self, id: FetchId, chunks: &[(ChunkId, usize)]) {
        let coming = |&(chunk, _): &_| (chunk, Coming { fetches: vec![id], piece: None });
        self.loading.extend(chunks.iter().map(coming));
    }

    /// Asks for chunks of an object whose index is known.
    fn request_parts(
        &mut self,
        object: ObjectId,
        path: &Rc<str>,
        index: &Index,
        chunks: &[(ChunkId, usize)],
    ) {
        let number = object.array as usize;
        let (Some(array), Some(grid)) = (self.dataset.arrays.get(number), self.grids.get(number))
        else {
            return;
        };
        let most = grid.most_stored();
        let (mut absent, mut damaged) = (Vec::new(), Vec::new());
        // Whoever is in a hurry must not wait for what others want from the same place.
        let mut by_rank: BTreeMap<Option<u8>, Vec<_>> = BTreeMap::new();
        for &(chunk, place) in chunks {
            // It may have waited for something else so far.
            self.loading.remove(&chunk);
            let part = |number| Part { chunk, number, place: None };
            let parts = by_rank.entry(self.rank(chunk)).or_default();
            match index {
                Index::Absent => absent.push(chunk),
                Index::Shard(index) => match index.chunk(place) {
                    None => absent.push(chunk),
                    Some(range) if range.end - range.start > most => damaged.push(chunk),
                    Some(range) => parts.push((part(0), range)),
                },
                Index::Container(table) => {
                    let blocks = table.blocks(&container::plain_bytes(&array.meta, place));
                    for (number, block) in blocks.numbers.clone().enumerate() {
                        let Range { start, end } = table.place(block);
                        parts.push((part(number), start.into()..end.into()));
                    }
                    let parts = vec![None; blocks.numbers.len()];
                    let piece = Some(Piece { table: table.clone(), blocks, parts });
                    self.loading.insert(chunk, Coming { fetches: Vec::new(), piece });
                }
            }
        }
        for parts in by_rank.into_values() {
            for run in Run::join(parts, self.gap, MERGED.max(most)) {
                let (range, length, purpose) = run.into_request();
                self.enqueue(object, path.clone(), Some(range), length, purpose);
            }
        }
        for chunk in absent {
            self.deliver(chunk, &Chunk::Fill);
        }
        if !damaged.is_empty() {
            self.refuse(&damaged, &damaged_index(path));
        }
    }

    fn enqueue(
        &mut self,
        object: ObjectId,
        path: Rc<str>,
        range: Option<ByteRange>,
        limit: u64,
        purpose: Purpose,
    ) -> FetchId {
        self.next += 1;
        let id = FetchId(self.next);
        if let Purpose::Parts(parts) = &purpose {
            for part in parts {
                let fetches = &mut self.loading.entry(part.chunk).or_default().fetches;
                if !fetches.contains(&id) {
                    fetches.push(id);
                }
            }
        }
        let samples = |chunk: ChunkId| {
            self.grids.get(chunk.array as usize).map_or(0, |grid| grid.extent(chunk).samples())
        };
        let samples = match &purpose {
            Purpose::Index(_) => 0,
            Purpose::Container(object) => self.level(*object).map_or(0, |(_, grid)| {
                grid.chunks_in(*object).map(|(chunk, _)| samples(chunk)).sum()
            }),
            // A chunk counts where its first part is.
            Purpose::Parts(parts) => {
                let first = parts.iter().filter(|part| part.number == 0);
                first.map(|part| samples(part.chunk)).fold(0, u64::saturating_add)
            }
        };
        let is_fresh = self.doubted.contains(&object);
        let fetch = Fetch { id, path: path.to_string(), range, limit, samples, is_fresh };
        let is_exact = matches!(range, Some(ByteRange::From { .. } | ByteRange::Last { .. }));
        let bytes = samples.saturating_mul(self.info().voxel.size() as u64);
        let pending = Pending { purpose, path, limit, is_exact, bytes, arrived: 0, before: 0 };
        self.queue.insert(id, (fetch, pending));
        id
    }

    /// Takes the fetch out of the queue that the most urgent request is waiting for, if it may
    /// begin.
    fn next_fetch(&mut self) -> Option<(Fetch, Pending)> {
        if self.queue.is_empty() {
            return None;
        }
        let most = self.limits.fetches.max(1);
        let is_full = self.is_full();
        let may_begin = |task: &&Task| {
            let is_look = task.rank == LOOK_RANK && task.goal.is_look();
            self.pending.len() < if is_look { most.min(FETCHES_FOR_A_LOOK) } else { most }
                && !(is_full && task.rank >= PATIENT_RANK)
        };
        let tasks = self.tasks.iter().filter(may_begin);
        let id = tasks.flat_map(|task| &task.missing).find_map(|chunk| {
            let fetches = &self.loading.get(chunk)?.fetches;
            fetches.iter().copied().find(|id| self.queue.contains_key(id))
        })?;
        let (fetch, mut pending) = self.queue.remove(&id)?;
        pending.before = self.arrived();
        Some((fetch, pending))
    }

    /// Whether what can wait has enough on its way.
    fn is_full(&self) -> bool {
        let coming = self.pending.values().map(|pending| pending.bytes - pending.arrived);
        coming.fold(0, u64::saturating_add) >= self.window
    }

    /// What has come over the line so far, decoded.
    fn arrived(&self) -> u64 {
        let arrived = self.pending.values().map(|pending| pending.arrived);
        arrived.fold(self.came, u64::saturating_add)
    }

    /// Says that so many bytes of an answer are there, and how long it is if the server has said
    /// so. Returns whether the next fetch may begin now. Fetches that begin together end together,
    /// and if the next ones waited for that, the line would be idle until their answers begin.
    pub fn arriving(&mut self, id: FetchId, bytes: u64, length: Option<u64>) -> bool {
        let was_full = self.is_full();
        if let Some(pending) = self.pending.get_mut(&id) {
            // It may be packed. As much of its content is there as of the answer itself.
            let part = bytes.saturating_mul(pending.bytes).checked_div(length.unwrap_or(0));
            pending.arrived = part.unwrap_or(bytes).min(pending.bytes);
        }
        was_full && !self.is_full()
    }

    /// Says how long an answer took, and how long until it began, before its result is reported.
    /// This is for answers that came over the line: a cache says nothing about it.
    pub fn took(&mut self, id: FetchId, ms: f64, until_begin_ms: f64) {
        let Some(pending) = self.pending.get_mut(&id) else { return };
        let before = pending.before;
        // From now on it is one of those that are complete.
        self.came = self.came.saturating_add(pending.bytes);
        pending.arrived = 0;
        let arrived = self.arrived().saturating_sub(before);
        // An index brings no samples. If it came alone, it does not tell how fast the line is.
        if arrived > 0 {
            let rate = num::count(arrived) / ms.max(1.0);
            self.window = u64::from(num::ceil_u32(rate * (WAIT_MS + until_begin_ms)));
        }
    }

    /// Reports the result of a fetch.
    pub fn fetched(&mut self, id: FetchId, result: Fetched) {
        // An aborted fetch may still report.
        let Some(pending) = self.pending.remove(&id) else { return };
        self.loading_index.retain(|_, other| *other != id);
        self.loading_whole.retain(|_, whole| whole.id != id);
        // What has broken off goes on from there next time, with the help of the cache.
        let is_lost = matches!(result, Fetched::Failed(failure) if failure != Failure::Damaged);
        if let Err(error) = self.take_in(id, pending, result) {
            let chunks = self.awaiting(id);
            if is_lost {
                self.fail(&chunks, &error);
            } else {
                self.refuse(&chunks, &error);
            }
        }
        self.finish_tasks();
    }

    /// Takes the chunks that wait for a fetch from the list of those that are on their way.
    fn awaiting(&mut self, id: FetchId) -> Vec<ChunkId> {
        let awaiting = self.loading.extract_if(.., |_, coming| coming.fetches.contains(&id));
        awaiting.map(|(chunk, _)| chunk).collect()
    }

    fn take_in(&mut self, id: FetchId, pending: Pending, result: Fetched) -> Result<(), ReadError> {
        let bytes = pending.accept(result)?;
        let Pending { purpose, path, limit, .. } = pending;
        match purpose {
            Purpose::Index(object) => self.take_index(id, object, &path, limit, bytes),
            Purpose::Container(object) => match bytes {
                Some(bytes) => {
                    let table = self.read_table(object, &path, &bytes)?;
                    let table = table.filter(|table| table.stored() == bytes.len());
                    let table = table.ok_or_else(|| damaged(&path, "Blosc"))?;
                    self.take_container(object, &path, table, bytes)
                }
                // There is no such object.
                None => self.take_index(id, object, &path, limit, None),
            },
            Purpose::Parts(parts) => {
                let bytes = bytes.map(Bytes::new);
                for Part { chunk, number, place } in parts {
                    let Some(bytes) = &bytes else {
                        self.loading.remove(&chunk);
                        self.kept.keep_fill(chunk);
                        self.deliver(chunk, &Chunk::Fill);
                        continue;
                    };
                    let bytes = bytes.part(place.unwrap_or(0..bytes.len()));
                    self.take_part(id, chunk, number, bytes, &path)?;
                }
                Ok(())
            }
        }
    }

    /// Takes in where the chunks of an object are, and asks for those that waited for it.
    fn take_index(
        &mut self,
        id: FetchId,
        object: ObjectId,
        path: &Rc<str>,
        limit: u64,
        bytes: Option<Vec<u8>>,
    ) -> Result<(), ReadError> {
        let index = match (bytes, self.level(object)) {
            (Some(bytes), Some((array, grid))) => match &array.meta.division {
                Division::Shard(shard) => {
                    let index = ShardIndex::parse(shard, grid.chunks_per_object(), &bytes);
                    Some(Index::Shard(Rc::new(index.ok_or_else(|| damaged_index(path))?)))
                }
                _ => {
                    let piece = grid.chunk_bytes;
                    let table = self.read_table(object, path, &bytes)?;
                    if (bytes.len() as u64) < limit {
                        // This is all there is. Or is it only all that has arrived?
                        let table = table.filter(|table| table.stored() == bytes.len());
                        let failure = Failure::Server;
                        let lost = || ReadError::Load { path: path.to_string(), failure };
                        return self.take_container(object, path, table.ok_or_else(lost)?, bytes);
                    }
                    let table = table.filter(|it| container::can_be_cut(it.block() as u64, piece));
                    table.map(|table| Index::Container(Rc::new(table)))
                }
            },
            _ => Some(Index::Absent),
        };
        // Some of those that wait may not be wanted any more.
        let mut chunks = self.awaiting(id);
        chunks.retain(|chunk| self.is_missed(*chunk));
        let Some(grid) = self.grids.get(object.array as usize) else { return Ok(()) };
        let chunks: Vec<_> = chunks.iter().map(|&chunk| (chunk, grid.object(chunk).1)).collect();
        match index {
            Some(index) => {
                self.keep_index(object, index.clone());
                // They take it from here. Whether there is room to keep it must not matter.
                self.request_parts(object, path, &index, &chunks);
            }
            // The blocks are not what the settings say. Now we know, and can ask better.
            None => {
                let first = |task: &&Task| chunks.iter().any(|(c, _)| task.missing.contains(c));
                let rank = self.tasks.iter().find(first).map_or(u8::MAX, |task| task.rank);
                self.request(object, rank, &chunks);
            }
        }
        Ok(())
    }

    fn keep_index(&mut self, object: ObjectId, index: Index) {
        let bytes = match &index {
            Index::Absent => 0,
            Index::Shard(index) => index.size(),
            Index::Container(table) => table.memory(),
        };
        self.indexes.put(object, bytes + Indexes::ENTRY, || index);
    }

    /// Reads the table of a container from its first bytes, and learns how the blocks of this
    /// level are written. `None` if the table is longer than these bytes.
    fn read_table(
        &mut self,
        object: ObjectId,
        path: &str,
        start: &[u8],
    ) -> Result<Option<Table>, ReadError> {
        let refuse = |error| ReadError::Decode { path: path.to_owned(), error };
        let bytes = self.level(object).map_or(0, |(array, _)| array.meta.object_bytes());
        let table = match Table::read(start, usize::try_from(bytes).unwrap_or(usize::MAX)) {
            Ok(Start::Table(table)) if table.stored() as u64 > most_stored(bytes) => {
                return Err(refuse(DecodeError::TooLarge));
            }
            Ok(start) => start,
            Err(error) => return Err(refuse(error)),
        };
        let (block, table) = match table {
            Start::Table(table) => (table.block(), Some(table)),
            Start::Unfinished { block } => (block, None),
        };
        if let Some(known) = self.blocks.get_mut(object.array as usize) {
            *known = block as u64;
        }
        Ok(table)
    }

    /// Takes in a container that has arrived as a whole.
    fn take_container(
        &mut self,
        object: ObjectId,
        path: &Rc<str>,
        table: Table,
        bytes: Vec<u8>,
    ) -> Result<(), ReadError> {
        let Some((array, grid)) = self.level(object) else { return Ok(()) };
        let refuse = |error| ReadError::Decode { path: path.to_string(), error };
        let bytes = Bytes::new(bytes);
        let mut pieces: Vec<(ChunkId, Stored)> = Vec::new();
        let mut last: Option<(Blocks, Bytes)> = None;
        for (chunk, place) in grid.chunks_in(object) {
            let blocks = table.blocks(&container::plain_bytes(&array.meta, place));
            let content = match last.take() {
                // Blocks may be larger than the pieces. Then these share them.
                Some((before, content)) if before.numbers == blocks.numbers => content,
                _ => {
                    let part = |block| {
                        let Range { start, end } = table.place(block);
                        bytes.get(start as usize..end as usize).unwrap_or_default()
                    };
                    let parts = blocks.numbers.clone().map(part);
                    Bytes::new(table.chunk(&blocks, parts).map_err(refuse)?)
                }
            };
            pieces.push((chunk, piece(&blocks, content.clone(), path)));
            last = Some((blocks, content));
        }
        if container::can_be_cut(table.block() as u64, grid.chunk_bytes) {
            self.keep_index(object, Index::Container(Rc::new(table)));
        }
        for (chunk, stored) in pieces {
            self.take_chunk(chunk, stored);
        }
        // Some of them may have been on their way alone.
        self.drop_unwanted();
        Ok(())
    }

    /// Takes in what a fetch has brought of a chunk.
    fn take_part(
        &mut self,
        id: FetchId,
        chunk: ChunkId,
        number: usize,
        bytes: Bytes,
        path: &Rc<str>,
    ) -> Result<(), ReadError> {
        // It may have come in another way.
        let coming = self.loading.get_mut(&chunk).filter(|coming| coming.fetches.contains(&id));
        let Some(coming) = coming else { return Ok(()) };
        let Some(Piece { table, blocks, parts }) = &mut coming.piece else {
            self.take_chunk(chunk, Stored { bytes, within: None, path: path.clone() });
            return Ok(());
        };
        if let Some(part) = parts.get_mut(number) {
            *part = Some(bytes);
        }
        if parts.iter().all(Option::is_some) {
            let content = table.chunk(blocks, parts.iter().flatten().map(|part| &**part));
            let refuse = |error| ReadError::Decode { path: path.to_string(), error };
            let stored = piece(blocks, Bytes::new(content.map_err(refuse)?), path);
            self.take_chunk(chunk, stored);
        }
        Ok(())
    }

    /// Takes in a chunk that has arrived.
    fn take_chunk(&mut self, chunk: ChunkId, stored: Stored) {
        self.loading.remove(&chunk);
        // Others that were fetched along may be the only ones still wanted.
        if self.is_missed(chunk) {
            self.arrived.insert(chunk, stored);
        } else {
            self.put_aside(chunk, &stored);
        }
    }

    /// Keeps a chunk that nobody has looked at yet and nobody needs now. It may be wanted again,
    /// and to fetch it was the expensive part.
    fn put_aside(&mut self, chunk: ChunkId, stored: &Stored) {
        let object = self.grids.get(chunk.array as usize).map(|grid| grid.object(chunk).0);
        // It may be damaged once more. Then it would be in the way of one that is right.
        if object.is_some_and(|object| !self.doubted.contains(&object)) {
            self.kept.keep_stored(chunk, stored);
        }
    }

    fn is_missed(&self, chunk: ChunkId) -> bool {
        self.rank(chunk).is_some()
    }

    /// The most urgent of the tasks that miss a chunk.
    fn rank(&self, chunk: ChunkId) -> Option<u8> {
        self.tasks.iter().filter(|task| task.missing.contains(&chunk)).map(|task| task.rank).min()
    }

    /// Something is wrong with what has come of these chunks of an object. The first time, all
    /// that is missing of it is fetched again, from the server itself, before anybody is told.
    fn refuse(&mut self, chunks: &[ChunkId], error: &ReadError) {
        let Some(&chunk) = chunks.first() else { return };
        let Some(grid) = self.grids.get(chunk.array as usize) else { return };
        let object = grid.object(chunk).0;
        // The damage may be in what says where they are.
        self.indexes.remove(&object);
        if !self.doubted.insert(object) {
            return self.fail(chunks, error);
        }
        // What else is here of it, or on its way, may be from the same time.
        let mut missing = Vec::new();
        for (chunk, _) in grid.chunks_in(object) {
            self.loading.remove(&chunk);
            self.arrived.remove(&chunk);
            self.kept.forget(chunk);
            if self.is_missed(chunk) {
                missing.push(chunk);
            }
        }
        self.drop_unwanted();
        let rank = missing.iter().filter_map(|chunk| self.rank(*chunk)).min();
        self.supply(rank.unwrap_or(u8::MAX), &missing);
    }

    /// Ends every task that misses one of these chunks.
    fn fail(&mut self, chunks: &[ChunkId], error: &ReadError) {
        let events = &mut self.events;
        self.tasks.retain(|task| {
            let hit = chunks.iter().any(|chunk| task.missing.contains(chunk));
            if hit {
                events.push_back(Event::Failed { job: task.job, error: error.clone() });
            }
            !hit
        });
        self.drop_unwanted();
    }

    /// Hands a chunk to every task that misses it.
    fn deliver(&mut self, chunk: ChunkId, content: &Chunk) {
        let number = chunk.array as usize;
        let (Some(array), Some(grid), Some(fill)) =
            (self.dataset.arrays.get(number), self.grids.get(number), self.fills.get(number))
        else {
            return;
        };
        let (bytes, is_fill): (&[u8], bool) = match content {
            Chunk::Samples(bytes) => (bytes, false),
            Chunk::Fill => (fill, true),
        };
        let (info, data_type) = (self.dataset.info(), array.meta.data_type);
        let samples = Samples { info, grid, chunk, data_type, bytes, is_fill };
        for task in &mut self.tasks {
            if task.missing.remove(&chunk) {
                task.goal.add(&samples);
            }
        }
    }

    /// Answers the tasks that miss nothing any more.
    fn finish_tasks(&mut self) {
        while let Some(at) = self.tasks.iter().position(|task| task.missing.is_empty()) {
            let more = self.tasks.get_mut(at).and_then(|task| {
                task.missing = task.goal.go_on(self.dataset.info(), &self.grids)?;
                Some(task.missing.iter().copied().collect::<Vec<_>>())
            });
            if let Some(more) = more {
                let rank = self.tasks.get(at).map_or(0, |task| task.rank);
                self.supply(rank, &more);
                continue;
            }
            let Task { job, goal, .. } = self.tasks.remove(at);
            let answer = goal.finish(self.dataset.info());
            self.events.push_back(Event::Done { job, answer });
        }
    }

    /// Stops everything that no task waits for. To be called after a task has gone.
    fn drop_unwanted(&mut self) {
        let wanted: BTreeSet<ChunkId> =
            self.tasks.iter().flat_map(|task| task.missing.iter().copied()).collect();
        let coming = wanted.iter().filter_map(|chunk| self.loading.get(chunk));
        let needed: BTreeSet<FetchId> =
            coming.flat_map(|coming| coming.fetches.iter().copied()).collect();
        for (id, _) in self.pending.extract_if(.., |id, _| !needed.contains(id)) {
            self.events.push_back(Event::Abort(id));
        }
        self.queue.retain(|id, _| needed.contains(id));
        self.loading_index.retain(|_, id| needed.contains(id));
        self.loading_whole.retain(|_, whole| needed.contains(&whole.id));
        self.loading.retain(|_, coming| coming.fetches.iter().all(|id| needed.contains(id)));
        let arrived = self.arrived.extract_if(.., |chunk, _| !wanted.contains(chunk));
        for (chunk, stored) in arrived.collect::<Vec<_>>() {
            self.put_aside(chunk, &stored);
        }
    }

    /// Decodes one chunk that has arrived: the first one that the most urgent task misses.
    fn decode_one(&mut self) -> bool {
        let arrived = |task: &Task| first_in_both(&task.missing, &self.arrived);
        let next = self.tasks.iter().find_map(arrived);
        let Some((chunk, stored)) =
            next.and_then(|chunk| Some((chunk, self.arrived.remove(&chunk)?)))
        else {
            self.last = None;
            return false;
        };
        match self.decode(chunk, &stored) {
            Ok(plain) => {
                let grid = self.grids.get(chunk.array as usize);
                let is_used_up = grid.map(|grid| grid.extent(chunk)).is_some_and(|extent| {
                    let mut waiting =
                        self.tasks.iter().filter(|task| task.missing.contains(&chunk));
                    waiting.any(|task| task.goal.uses_up(&extent))
                });
                self.kept.keep(chunk, &stored, &plain, is_used_up);
                self.deliver(chunk, &Chunk::Samples(plain));
            }
            Err(error) => {
                let path = stored.path.to_string();
                self.refuse(&[chunk], &ReadError::Decode { path, error });
            }
        }
        self.finish_tasks();
        true
    }

    /// The samples of a chunk, little-endian.
    fn decode(&mut self, chunk: ChunkId, stored: &Stored) -> Result<Bytes, DecodeError> {
        let array = self.dataset.arrays.get(chunk.array as usize);
        let Some(meta) = array.map(|array| &array.meta) else { return Ok(stored.bytes.clone()) };
        if let Some(Within { size, place }) = &stored.within {
            let blocks = match self.last.take() {
                Some([before, plain]) if before.is(&stored.bytes) => plain,
                _ => Bytes::new(self.decoder.decode(&stored.bytes, &meta.codecs, *size)?),
            };
            let piece = blocks.part(place.clone());
            if place.len() < *size {
                self.last = Some([stored.bytes.clone(), blocks]);
            }
            if !meta.big_endian {
                return Ok(piece);
            }
            let mut plain = piece.to_vec();
            samples::swap_bytes(&mut plain, meta.data_type);
            return Ok(Bytes::new(plain));
        }
        let size = usize::try_from(meta.chunk_bytes()).unwrap_or(usize::MAX);
        if meta.codecs.is_empty() && !meta.big_endian && stored.bytes.len() == size {
            return Ok(stored.bytes.clone());
        }
        let mut plain = self.decoder.decode(&stored.bytes, &meta.codecs, size)?;
        if meta.big_endian {
            samples::swap_bytes(&mut plain, meta.data_type);
        }
        Ok(Bytes::new(plain))
    }

    /// Says what to do next, after doing at most one chunk's worth of work.
    pub fn poll(&mut self) -> Progress {
        if let Some(event) = self.events.pop_front() {
            return Progress::Event(event);
        }
        if let Some((fetch, pending)) = self.next_fetch() {
            self.pending.insert(fetch.id, pending);
            return Progress::Event(Event::Fetch(fetch));
        }
        if self.decode_one() { Progress::Working } else { Progress::Idle }
    }
}

fn damaged_index(path: &str) -> ReadError {
    damaged(path, "shard index")
}

fn damaged(path: &str, what: &'static str) -> ReadError {
    ReadError::Decode { path: path.to_owned(), error: DecodeError::Damaged(what) }
}

/// A piece of a container, in blocks that hold it.
fn piece(blocks: &Blocks, bytes: Bytes, path: &Rc<str>) -> Stored {
    let within = Within { size: blocks.size, place: blocks.wanted.clone() };
    Stored { bytes, within: Some(within), path: path.clone() }
}

/// The first chunk that is in both. Each side skips what the other does not have, so that
/// thousands of small chunks do not take thousands of steps each.
fn first_in_both(
    missing: &BTreeSet<ChunkId>,
    arrived: &BTreeMap<ChunkId, Stored>,
) -> Option<ChunkId> {
    let mut chunk = missing.first()?;
    loop {
        let (next, _) = arrived.range(chunk..).next()?;
        if next == chunk {
            return Some(*chunk);
        }
        chunk = missing.range(next..).next()?;
        if chunk == next {
            return Some(*chunk);
        }
    }
}

#[cfg(test)]
mod tests;
