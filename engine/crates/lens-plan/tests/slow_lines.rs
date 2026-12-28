//! How the planner uses a line with latency and limited bandwidth.
//!
//! The numbers are the ones that matter to people: when something appears, when it is
//! sharp, and how many steps somebody sees who scrubs faster than data arrives.

#![expect(clippy::unwrap_used, clippy::panic, reason = "this is test code")]

use std::{
    array,
    collections::{HashMap, HashSet},
    ops::Range,
};

use lens_core::{
    Axis, BlockKey, BlockRequest, BrickKey, BrickShape, BrickStats, ChannelInfo, Level,
    LevelGeometry, Reduction, Semantics, SourceInfo, Space, VoxelType, Window,
    color::Rgb,
    glam::{DVec3, UVec2, UVec3},
    source::{ChunkShape, Registration},
    view::{Detail, Look, Stage, View, Viewport},
};
use lens_plan::{Job, Limits, LoadLimits, Plan, Planner, State, frame::Page};

/// Milliseconds between two refreshes of the screen.
const FRAME: f64 = 16.0;

#[derive(Clone, Copy)]
struct Line {
    latency_ms: f64,
    mbit: f64,
}

impl Line {
    fn bytes_per_ms(self) -> f64 {
        self.mbit * 1e6 / 8.0 / 1000.0
    }
}

const HOME: Line = Line { latency_ms: 50.0, mbit: 50.0 };
const CAMPUS: Line = Line { latency_ms: 40.0, mbit: 200.0 };
const GIGABIT: Line = Line { latency_ms: 6.0, mbit: 900.0 };

/// What the engine allows on a computer, and on a phone.
const COMPUTER: Limits = Limits {
    gpu_bytes: 512 << 20,
    slices_bytes: None,
    texture_edge: 2048,
    cube_edge: 64,
    block_bytes: 16 << 20,
    loading: LoadLimits { jobs: 24, bytes: 128 << 20 },
};
const PHONE: Limits = Limits {
    gpu_bytes: 160 << 20,
    slices_bytes: Some(160 << 20),
    block_bytes: 4 << 20,
    loading: LoadLimits { jobs: 8, bytes: 32 << 20 },
    ..COMPUTER
};

/// A chunk of the file: its level, and its number along x, y, z, the channels and time.
type Chunk = (u32, [u32; 5]);
/// Those for slices across x, y and z are named as if they were of further levels.
const ACROSS: u32 = 100;

struct Transfer {
    chunks: Vec<Chunk>,
    /// The data worker that asked for it, when, and what had come over the line for it then.
    worker: usize,
    asked_at: f64,
    came_before: f64,
    samples: u64,
    /// Until the answer begins, in all
    latency_ms: f64,
    /// and from now on.
    wait_ms: f64,
    /// What the server has yet to read for it then, in bytes.
    work: f64,
    bytes: f64,
}

/// The data workers of a computer. Each of them goes on with its most urgent block, by the same
/// rules as `lens_data::Reader`, which has tests of its own for them.
struct Workers {
    /// Which of them has the blocks of a chunk.
    owners: HashMap<u64, usize>,
    /// What has come over the line for each,
    came: [f64; WORKERS],
    /// and how much may be on its way for blocks that can wait.
    windows: [f64; WORKERS],
    /// Answers that come at the same time. The others wait for their turn in the browser.
    connections: usize,
}

const WORKERS: usize = 6;
/// A worker waits for no more answers than this,
const FETCHES: usize = 24;
/// and for blocks that can wait, for no more than arrives in this time and until the next answer
/// begins. As long as no answer has told how much that is, it is this.
const WAIT_MS: f64 = 250.0;
const FIRST_WINDOW: f64 = (4 << 20) as f64;
/// Parts of an answer arrive about so often.
const PART_MS: f64 = 8.0;
/// Connections to a server that speaks HTTP/1.1. With HTTP/2 there is one, and all share it.
const HTTP_1: usize = 6;
const HTTP_2: usize = usize::MAX;

/// A browser with a planner, and a server that sends everything at the same time. What has
/// arrived once stays in the browser's cache.
struct Browser {
    planner: Planner,
    line: Line,
    now: f64,
    /// Without them, all chunks of a block are asked for at once.
    workers: Option<Workers>,
    /// Requested blocks with the chunks that are missing.
    jobs: Vec<(Job, HashSet<Chunk>)>,
    transfers: Vec<Transfer>,
    cache: HashSet<Chunk>,
    /// Containers with the time at which it is known where their chunks are.
    tables: HashMap<Chunk, f64>,
    /// What the browser has kept from an earlier visit.
    is_kept: fn(&Chunk) -> bool,
    /// Whether some answers take longer than others.
    is_uneven: bool,
    /// Which chunks have a single value. Packed, they are a thousandth of the others.
    is_empty: fn(&Chunk) -> bool,
    /// What the server reads in a millisecond, if that takes any time. It makes all levels but the
    /// first one from that.
    disk: Option<f64>,
    /// The samples that the server has sent since the last block, and the shortest time until an
    /// answer began.
    sent: (u64, Option<f64>),
    plan: Plan,
    /// Blocks that were requested before, to notice repetitions.
    seen: HashSet<(BrickShape, BlockKey)>,
    repeated: usize,
}

fn source(
    size: UVec3,
    voxel: VoxelType,
    factors: &[UVec3],
    chunk: impl Fn(UVec3) -> UVec3,
) -> SourceInfo {
    let levels = factors
        .iter()
        .map(|&factor| {
            let geometry = LevelGeometry::averaged(size, factor);
            let UVec3 { x, y, z } = chunk(geometry.size);
            Level {
                geometry,
                chunk: ChunkShape { x, y, z, c: 1, t: 1 },
                container: None,
                across: [None; 3],
                reduction: Reduction::Mean,
                computed: false,
            }
        })
        .collect();
    SourceInfo {
        voxel,
        exact: true,
        semantics: Semantics::Intensity,
        levels,
        registration: Registration::Declared,
        channels: vec![ChannelInfo::default()],
        times: 1,
        time_axis: None,
        is_film: false,
        space: Space::from_spacing(DVec3::ONE, None),
        no_data: None,
        initial_time: 0,
        initial_index: size / 2,
    }
}

fn halved(levels: u32, axes: UVec3) -> Vec<UVec3> {
    (0..levels).map(|level| UVec3::ONE + axes * ((1 << level) - 1)).collect()
}

fn edges(ChunkShape { x, y, z, c, t }: ChunkShape) -> [u32; 5] {
    [x, y, z, c, t]
}

/// The chunks that hold some of these samples.
fn touched(level: u32, shape: ChunkShape, samples: &[Range<u32>; 5]) -> Vec<Chunk> {
    let mut chunks = vec![(level, [0; 5])];
    for (axis, edge) in edges(shape).into_iter().enumerate() {
        let numbers = samples[axis].start / edge..=(samples[axis].end - 1) / edge;
        let along = |(level, index): Chunk| {
            numbers.clone().map(move |number| {
                let mut index = index;
                index[axis] = number;
                (level, index)
            })
        };
        chunks = chunks.into_iter().flat_map(along).collect();
    }
    chunks
}

/// The screen of a laptop: 1440 × 900 at two device pixels each.
fn stage(looks: &[Look]) -> Stage {
    let columns = if looks.len() > 1 { 2.0 } else { 1.0 };
    let (width, height) = (1440.0 / columns, 900.0 / columns);
    Stage {
        size: UVec2::new(2880, 1800),
        pixel_ratio: 2.0,
        viewports: looks
            .iter()
            .zip(0_u32..)
            .map(|(&look, id)| Viewport {
                id,
                look,
                x: f64::from(id % 2) * width,
                y: f64::from(id / 2) * height,
                width,
                height,
                background: Rgb::BLACK,
            })
            .collect(),
        ..Stage::default()
    }
}

impl Browser {
    /// Opens a source on a computer.
    fn new(info: SourceInfo, looks: &[Look], channels: usize, line: Line) -> Self {
        Self::within(COMPUTER, info, looks, channels, line)
    }

    fn within(
        limits: Limits,
        info: SourceInfo,
        looks: &[Look],
        channels: usize,
        line: Line,
    ) -> Self {
        let mut planner = Planner::new(limits);
        let mut view = View::first(&info);
        view.channels.truncate(channels);
        for channel in &mut view.channels {
            channel.window = Some(Window::new(0.0, 100.0));
        }
        planner.open(info).unwrap();
        planner.set_view(&view);
        planner.set_stage(stage(looks));
        Self {
            planner,
            line,
            now: 0.0,
            workers: None,
            jobs: Vec::new(),
            transfers: Vec::new(),
            cache: HashSet::new(),
            tables: HashMap::new(),
            is_kept: |_| false,
            is_uneven: false,
            is_empty: |_| false,
            disk: None,
            sent: (0, None),
            plan: Plan::default(),
            seen: HashSet::new(),
            repeated: 0,
        }
    }

    /// The same with data workers, and so many connections to the server.
    fn with_workers(self, connections: usize) -> Self {
        let (came, windows) = ([0.0; WORKERS], [FIRST_WINDOW; WORKERS]);
        let workers = Workers { owners: HashMap::new(), came, windows, connections };
        Self { workers: Some(workers), ..self }
    }

    /// What a number in the name of a chunk stands for.
    fn level(&self, number: u32) -> Level {
        let levels = &self.planner.source().unwrap().levels;
        match number.checked_sub(ACROSS) {
            Some(axis) => levels[0].cut_across(Some(Axis::ALL[axis as usize])),
            None => levels[number as usize],
        }
    }

    /// The number of the chunks that a block is cut from.
    fn number(&self, BlockRequest { brick, key, .. }: BlockRequest) -> u32 {
        let across = self.level(key.level).across;
        let own = (ACROSS..)
            .zip(Axis::ALL)
            .find(|(_, axis)| brick.normal() == Some(*axis) && across[axis.index()].is_some());
        own.map_or(key.level, |(number, _)| number)
    }

    /// The samples of a level along x, y, z, the channels and time.
    fn size(&self, level: u32) -> [u32; 5] {
        let source = self.planner.source().unwrap();
        let UVec3 { x, y, z } = self.level(level).geometry.size;
        [x, y, z, u32::try_from(source.channels.len()).unwrap(), source.times]
    }

    /// The samples of a block.
    fn block(&self, BlockRequest { brick, shape, key }: BlockRequest) -> [Range<u32>; 5] {
        let UVec3 { x, y, z } = shape.bricks * brick.size();
        let [i, j, k] = key.coord;
        let block =
            [(i, x), (j, y), (k, z), (key.channel, shape.channels), (key.time, shape.times)];
        let size = self.size(key.level);
        array::from_fn(|axis| {
            let (index, length) = block[axis];
            index * length..((index + 1) * length).min(size[axis])
        })
    }

    /// The samples of a chunk that belong to the picture. What a chunk at the edge has beyond it
    /// hardly takes any room on the line.
    fn extent(&self, shape: ChunkShape, (level, index): Chunk) -> [Range<u32>; 5] {
        let (edges, size) = (edges(shape), self.size(level));
        array::from_fn(|axis| {
            let first = index[axis] * edges[axis];
            first..(first + edges[axis]).min(size[axis])
        })
    }

    fn samples(&self, chunk: Chunk) -> u64 {
        let extent = self.extent(self.level(chunk.0).chunk, chunk);
        extent.iter().map(|range| u64::from(range.end - range.start)).product()
    }

    /// What has to be sent for a block, answer by answer.
    fn answers(&mut self, request: BlockRequest) -> Vec<(Vec<Chunk>, f64)> {
        let level = self.number(request);
        let Level { chunk, container, .. } = self.level(level);
        let latency_ms = self.line.latency_ms;
        let region = self.block(request);
        let is_missing = |chunk: &Chunk| !self.cache.contains(chunk);
        let Some(shape) = container else {
            let chunks = touched(level, chunk, &region).into_iter().filter(is_missing);
            return chunks.map(|chunk| (vec![chunk], latency_ms)).collect();
        };
        let mut answers = Vec::new();
        for whole in touched(level, shape, &region) {
            let extent = self.extent(shape, whole);
            let all = touched(level, chunk, &extent);
            let part = array::from_fn(|axis| {
                region[axis].start.max(extent[axis].start)..region[axis].end.min(extent[axis].end)
            });
            let needed: Vec<_> =
                touched(level, chunk, &part).into_iter().filter(is_missing).collect();
            if needed.is_empty() {
            } else if needed.len() * 2 >= all.len() {
                answers.push((all, latency_ms));
            } else {
                // First where its chunks are, and then the chunks.
                let known = *self.tables.entry(whole).or_insert(self.now + latency_ms);
                let wait_ms = latency_ms + (known - self.now).max(0.0);
                answers.extend(needed.into_iter().map(|chunk| (vec![chunk], wait_ms)));
            }
        }
        answers
    }

    fn plan(&mut self) {
        let plan = self.planner.plan(self.now);
        self.jobs.retain(|(job, _)| !plan.cancel.contains(&job.id));
        for job in &plan.start {
            if !self.seen.insert((job.request.brick, job.request.key)) {
                self.repeated += 1;
            }
            let number = self.number(job.request);
            let shape = self.level(number).chunk;
            let mut missing = touched(number, shape, &self.block(job.request));
            missing.retain(|chunk| !self.cache.contains(chunk));
            self.jobs.push((*job, missing.into_iter().collect()));
            if self.workers.is_none() {
                for (chunks, wait_ms) in self.answers(job.request) {
                    self.ask(0, chunks, wait_ms);
                }
            }
        }
        if !plan.cancel.is_empty() {
            let jobs = &self.jobs;
            self.transfers
                .retain(|t| jobs.iter().any(|(_, need)| t.chunks.iter().any(|c| need.contains(c))));
        }
        self.plan = plan;
        self.fetch();
    }

    /// Asks for chunks, unless they are on their way already.
    fn ask(&mut self, worker: usize, chunks: Vec<Chunk>, wait_ms: f64) {
        let is_coming = |chunk| self.transfers.iter().any(|t| t.chunks.contains(chunk));
        if chunks.iter().all(is_coming) {
            return;
        }
        let samples: u64 = chunks.iter().map(|&chunk| self.samples(chunk)).sum();
        let size = self.planner.source().unwrap().voxel.size() as f64;
        let came_before = self.workers.as_ref().map_or(0.0, |workers| workers.came[worker]);
        let (_, [_, _, z, _, t]) = chunks[0];
        let slow = if self.is_uneven && (z + t) % 5 == 0 { 3.0 } else { 1.0 };
        let packed = if chunks.iter().all(self.is_empty) { 1000.0 } else { 1.0 };
        // Otherwise it is read and decoded.
        let is_sent = !chunks.iter().all(self.is_kept);
        let bytes = if is_sent { samples as f64 * size } else { 0.0 };
        let [base, own] = [0, chunks[0].0].map(|at| self.level(at));
        let [all, here] = [base, own].map(|level| level.geometry.size.as_dvec3());
        // A few columns are cut from whole rows.
        let is_across_x = chunks[0].0 == ACROSS;
        let rows = if is_across_x { base.chunk_size().x / own.chunk_size().x } else { 1 };
        let read = bytes * (all / here).element_product() * f64::from(rows);
        self.transfers.push(Transfer {
            chunks,
            worker,
            asked_at: self.now,
            came_before,
            samples: if is_sent { samples } else { 0 },
            latency_ms: if is_sent { self.line.latency_ms * slow } else { 0.0 },
            wait_ms: if is_sent { wait_ms * slow } else { 8.0 },
            work: if self.disk.is_some() { read } else { 0.0 },
            bytes: bytes / packed,
        });
    }

    /// Lets every data worker ask for what it may.
    fn fetch(&mut self) {
        let Some(workers) = &mut self.workers else { return };
        let mut lists = [const { Vec::new() }; WORKERS];
        for (job, _) in &self.jobs {
            let next = workers.owners.len() % WORKERS;
            lists[*workers.owners.entry(job.affinity).or_insert(next)].push(*job);
        }
        let windows = workers.windows;
        for (worker, mut jobs) in lists.into_iter().enumerate() {
            jobs.sort_by_key(|job| job.rank);
            for job in jobs {
                for (chunks, wait_ms) in self.answers(job.request) {
                    let own = || self.transfers.iter().filter(|t| t.worker == worker);
                    let (count, coming) = (own().count(), own().map(|t| t.bytes).sum::<f64>());
                    let is_full = count > 0 && coming >= windows[worker];
                    if count == FETCHES || is_full && job.rank >= 2 {
                        break;
                    }
                    self.ask(worker, chunks, wait_ms);
                }
            }
        }
    }

    /// Lets time pass until something arrives, but not beyond `end`. The line is shared by
    /// everything that is being sent.
    fn wait(&mut self, end: f64) -> bool {
        while self.now < end {
            let connections = self.workers.as_ref().map_or(HTTP_2, |workers| workers.connections);
            let active = || self.transfers.iter().take(connections);
            let begun = || active().filter(|t| t.wait_ms <= 0.0);
            let working = begun().filter(|t| t.work > 0.0).count();
            let sending = begun().count() - working;
            let share = self.line.bytes_per_ms() / sending.max(1) as f64;
            let reads = self.disk.unwrap_or(f64::INFINITY) / working.max(1) as f64;
            let next = |t: &Transfer| match t {
                t if t.wait_ms > 0.0 => t.wait_ms,
                t if t.work > 0.0 => t.work / reads,
                t => t.bytes / share,
            };
            let most = if self.workers.is_some() { PART_MS } else { f64::INFINITY };
            let ms = active().map(next).fold(most.min(end - self.now), f64::min).max(1e-3);
            self.now += ms;
            for transfer in self.transfers.iter_mut().take(connections) {
                if transfer.wait_ms > 0.0 {
                    transfer.wait_ms -= ms;
                } else if transfer.work > 0.0 {
                    transfer.work -= reads * ms;
                    transfer.latency_ms += ms;
                } else {
                    transfer.bytes -= share * ms;
                    if let Some(workers) = &mut self.workers {
                        workers.came[transfer.worker] += share * ms;
                    }
                }
            }
            let done: Vec<_> = self.transfers.extract_if(.., |t| t.bytes <= 0.5).collect();
            for transfer in &done {
                if let Some(workers) = self.workers.as_mut().filter(|_| transfer.samples > 0) {
                    let came = workers.came[transfer.worker] - transfer.came_before;
                    let rate = came / (self.now - transfer.asked_at).max(1.0);
                    workers.windows[transfer.worker] = rate * (WAIT_MS + transfer.latency_ms);
                }
                self.cache.extend(&transfer.chunks);
                if transfer.samples > 0 {
                    let (samples, after_ms) = &mut self.sent;
                    *samples += transfer.samples;
                    *after_ms = Some(after_ms.unwrap_or(f64::INFINITY).min(transfer.latency_ms));
                }
                for (_, missing) in &mut self.jobs {
                    missing.retain(|chunk| !transfer.chunks.contains(chunk));
                }
            }
            self.fetch();
            if self.deliver() {
                return true;
            }
        }
        false
    }

    /// What is in a brick: different samples, unless its chunk is empty.
    fn stats(&self, brick: BrickShape, key: BrickKey) -> BrickStats {
        let source = self.planner.source().unwrap();
        let varies = |level: u32, coord: UVec3| {
            let [x, y, z, c, t] = edges(source.levels[level as usize].chunk);
            let UVec3 { x, y, z } = coord * brick.size() / UVec3::new(x, y, z);
            !(self.is_empty)(&(level, [x, y, z, key.channel / c, key.time / t]))
        };
        let step = |part: u32| UVec3::new(part, part >> 1, part >> 2) & 1;
        let coord = UVec3::from(key.coord);
        let below = |part: &u32| key.level == 0 || varies(key.level - 1, coord * 2 + step(*part));
        let (high, parts) = if varies(key.level, coord) {
            (90.0, (0..8).filter(below).map(|part| 1 << part).sum())
        } else {
            (0.0, 0)
        };
        BrickStats { range: Some((0.0, high)), has_missing: false, absent: false, parts }
    }

    /// Hands over the blocks whose chunks are all there.
    fn deliver(&mut self) -> bool {
        let done: Vec<_> = self.jobs.extract_if(.., |(_, missing)| missing.is_empty()).collect();
        for (job, _) in &done {
            let source = self.planner.source().unwrap();
            let request = job.request;
            let grid = request.brick.grid(source.levels[request.key.level as usize].geometry.size);
            let channels = u32::try_from(source.channels.len()).unwrap();
            let bricks: Vec<_> = request
                .shape
                .bricks_of(request.key, grid, channels, source.times)
                .map(|key| (key, self.stats(request.brick, key)))
                .collect();
            let (samples, after_ms) = std::mem::take(&mut self.sent);
            self.planner.sent(job.id, samples, after_ms);
            self.planner.arrived(job, &bricks, self.now);
        }
        !done.is_empty()
    }

    /// Runs until a moment, with a plan for every refresh of the screen.
    fn run(&mut self, end: f64) {
        while self.now < end {
            self.plan();
            self.deliver();
            let next = (self.now + FRAME).min(end);
            while self.wait(next) {}
        }
    }

    /// The time from now until something is true.
    fn until(&mut self, is_true: impl Fn(&Plan) -> bool) -> f64 {
        let start = self.now;
        while self.now < start + 60_000.0 {
            self.plan();
            if is_true(&self.plan) {
                return self.now - start;
            }
            // Planning for every single block would take the test long and change nothing.
            let next = self.now + FRAME;
            if self.deliver() || self.wait(self.plan.wake.unwrap_or(f64::INFINITY)) {
                while self.wait(next) {}
            }
        }
        panic!("not after a minute: {:?}", self.plan.report);
    }

    fn set(&mut self, change: impl FnOnce(&mut View)) {
        let mut view = self.planner.view().unwrap().clone();
        change(&mut view);
        self.planner.set_view(&view);
    }
}

/// Whether every viewport shows something everywhere.
fn covered(plan: &Plan) -> bool {
    let viewports = &plan.report.viewports;
    !viewports.is_empty() && viewports.iter().all(|v| v.state != State::Loading)
}

/// Whether the first one does.
fn is_there(plan: &Plan) -> bool {
    plan.report.viewports.first().is_some_and(|viewport| viewport.state != State::Loading)
}

/// Whether it shows all details.
fn is_sharp(plan: &Plan) -> bool {
    plan.report.viewports.first().is_some_and(|viewport| viewport.state == State::Complete)
}

/// Whether every viewport shows what was asked for.
fn complete(plan: &Plan) -> bool {
    plan.report.viewports.iter().all(|viewport| viewport.state == State::Complete)
}

/// What somebody sees who takes one step after the other.
#[derive(Debug)]
struct Scrub {
    /// Different moments that were on screen.
    seen: usize,
    /// The longest time in which the picture did not change, in milliseconds.
    freeze: f64,
    /// Share of the frames in which the newest moment was on screen,
    up_to_date: f64,
    /// and in full detail.
    sharp: f64,
}

/// Ten steps a second.
fn scrub(browser: &mut Browser, steps: u32, step: impl Fn(&mut View, u32)) -> Scrub {
    scrub_every(browser, 100.0, steps, step)
}

fn scrub_every(browser: &mut Browser, ms: f64, steps: u32, step: impl Fn(&mut View, u32)) -> Scrub {
    let (mut shown, mut seen) = (browser.plan.report.shown, 0);
    let (mut changed_at, mut freeze) = (browser.now, 0.0_f64);
    let (mut frames, mut up_to_date, mut sharp) = (0, 0, 0);
    for number in 1..=steps {
        browser.set(|view| step(view, number));
        let end = browser.now + ms;
        while browser.now < end {
            browser.run((browser.now + FRAME).min(end));
            frames += 1;
            let view = browser.planner.view().unwrap();
            let moment = browser.plan.report.shown;
            let focus = view.focus.round().as_ivec3();
            let is_newest = moment.time == view.time && moment.slices == focus;
            up_to_date += usize::from(is_newest);
            sharp += usize::from(is_newest && complete(&browser.plan));
            if moment != shown {
                (shown, seen) = (moment, seen + 1);
                changed_at = browser.now;
            }
            freeze = freeze.max(browser.now - changed_at);
        }
    }
    let share = |count: usize| count as f64 / f64::from(frames);
    Scrub { seen, freeze, up_to_date: share(up_to_date), sharp: share(sharp) }
}

/// An uncompressed fMRI file: 1200 volumes with chunks of one plane, without coarser levels.
fn functional() -> SourceInfo {
    let size = UVec3::new(91, 109, 91);
    let mut info = source(size, VoxelType::F32, &[UVec3::ONE], |s| UVec3::new(s.x, s.y, 1));
    info.times = 1200;
    info
}

/// A scan with each slice in a chunk of its own, and coarse levels in thick ones, as often in
/// files.
fn scan() -> SourceInfo {
    source(UVec3::new(512, 512, 200), VoxelType::I16, &halved(3, UVec3::ONE), |s| {
        if s.x == 512 { UVec3::new(512, 512, 1) } else { UVec3::new(128, 128, 32) }
    })
}

/// Images of a microscope, each in one chunk, as large as they were taken.
fn images(depth: u32) -> SourceInfo {
    let size = UVec3::new(1024, 1024, depth);
    source(size, VoxelType::U16, &halved(3, UVec3::new(1, 1, 0)), |s| s.with_z(1))
}

const FOUR_UP: [Look; 4] = [Look::Z, Look::Y, Look::X, Look::Volume];

#[test]
fn something_large_appears_at_once_and_then_gets_sharp() {
    let cube =
        source(UVec3::splat(2048), VoxelType::U16, &halved(5, UVec3::ONE), |_| UVec3::splat(64));
    let mut slide = source(
        UVec3::new(95_174, 91_416, 1),
        VoxelType::U8,
        &halved(8, UVec3::new(1, 1, 0)),
        |_| UVec3::new(1024, 1024, 1),
    );
    slide.channels = vec![ChannelInfo::default(); 3];
    for (info, look, channels) in [(cube, Look::Volume, 1_u8), (slide, Look::Z, 3)] {
        let coarsest = info.levels.last().unwrap().geometry.size.as_dvec3().element_product();
        let bytes = coarsest * info.voxel.size() as f64 * f64::from(channels);
        let alone = HOME.latency_ms + bytes / HOME.bytes_per_ms();

        let mut browser = Browser::new(info.clone(), &[look], channels.into(), HOME);
        let first = browser.until(covered);
        assert!(first < alone * 1.2, "{look:?}: {first} ms instead of {alone} ms");

        let mut browser = Browser::new(info, &[look], channels.into(), GIGABIT);
        let first = browser.until(covered);
        let complete = browser.until(complete);
        assert!(first < 60.0 && complete < 2600.0, "{look:?}: {first} ms, {complete} ms");
    }
}

#[test]
fn slices_do_not_wait_for_the_volume_beside_them() {
    let info = source(UVec3::new(512, 512, 300), VoxelType::I16, &halved(3, UVec3::ONE), |s| {
        UVec3::new(s.x, s.y, 1)
    });
    let mut browser = Browser::new(info, &FOUR_UP, 1, HOME);
    // The other viewports need every slice of the file, this one needs a single one.
    let axial = browser.until(is_sharp);
    assert!(axial < 900.0, "{axial} ms");
    browser.until(complete);
}

/// Every file opens with one slice. Somebody who then looks at it along all axes, and goes on to
/// another slice, does not wait for the first level of the volume, which takes seconds.
#[test]
fn the_next_slice_does_not_wait_for_the_volume() {
    let info = images(400);
    let bytes = 400.0 * bytes_of_a_slice(&info, 2);
    for line in [HOME, CAMPUS] {
        let alone = line.latency_ms + bytes / line.bytes_per_ms();
        for part in [0.1, 0.3, 0.5, 0.7, 0.9] {
            let mut browser = Browser::new(info.clone(), &FOUR_UP[..1], 1, line);
            browser.run(1000.0);
            browser.planner.set_stage(stage(&FOUR_UP));
            browser.run(1000.0 + part * alone);
            browser.set(|view| view.focus.z = 320.0);
            let slice = browser.until(is_there);
            assert!(slice < 1500.0, "{slice} ms, {part} of {alone} ms");
            browser.until(covered);
            let whole = browser.now - 1000.0;
            assert!(whole < alone * 1.1, "{whole} ms instead of {alone} ms for the volume");
        }
    }
}

/// A block of the volume, or of a slice across x, is cut from many images. While it is on its way,
/// it takes more memory than requests may have, and the line for seconds. A phone loads those of
/// slices only if somebody asks for them.
#[test]
fn the_next_slices_do_not_wait_for_a_block_of_large_images() {
    for (limits, depth) in [(COMPUTER, 100), (PHONE, 100), (PHONE, 400)] {
        for line in [HOME, CAMPUS] {
            let mut browser = Browser::within(limits, images(depth), &FOUR_UP, 1, line);
            browser.set(|view| view.slice_detail = Detail::Full);
            browser.until(covered);
            for z in [20.0, 80.0, 35.0, 65.0] {
                browser.run(browser.now + 700.0);
                browser.set(|view| view.focus = DVec3::new(10.0, 8.0, 1.0) * z);
                let ms = browser.until(covered);
                assert!(ms < 5.0 * FRAME, "{ms} ms, {} Mbit/s, {limits:?}", line.mbit);
            }
        }
    }
}

/// Once everything has arrived, the neighbours of a slice across x are loaded, too. Where a tile
/// begins, one of them is cut from a tile of every image.
#[test]
fn the_next_slice_does_not_wait_for_a_guess() {
    let size = UVec3::new(1024, 1024, 600);
    let chunks =
        |level| if level == size { UVec3::new(512, 512, 1) } else { UVec3::new(128, 128, 32) };
    let info = source(size, VoxelType::U16, &halved(4, UVec3::ONE), chunks);
    let mut browser = Browser::within(COMPUTER, info, &FOUR_UP, 1, CAMPUS);
    browser.until(complete);
    for z in [340.0, 380.0] {
        browser.run(browser.now + 1000.0);
        browser.set(|view| view.focus.z = z);
        let ms = browser.until(complete);
        assert!(ms < 500.0, "{ms} ms to slice {z}");
    }
}

/// The size of what one slice needs of a level of the file.
fn bytes_of_a_slice(info: &SourceInfo, level: usize) -> f64 {
    let Level { geometry, chunk, .. } = &info.levels[level];
    let depth = chunk.z.min(geometry.size.z);
    let samples = geometry.size.x * geometry.size.y * depth;
    f64::from(samples) * info.voxel.size() as f64 * info.channels.len() as f64
}

/// Neighbouring slices and time points are loaded ahead. While nobody has moved, that is a
/// guess, and the picture that somebody waits for comes before it.
#[test]
fn guesses_wait_for_the_picture() {
    let size = UVec3::new(768, 512, 80);
    let tiles = |_| UVec3::new(256, 256, 1);
    let mut info = source(size, VoxelType::U16, &halved(2, UVec3::new(1, 1, 0)), tiles);
    info.channels = vec![ChannelInfo::default(); 4];
    info.times = 6;
    let bytes = bytes_of_a_slice(&info, 0) + bytes_of_a_slice(&info, 1);
    for line in [CAMPUS, HOME] {
        let mut browser = Browser::new(info.clone(), &[Look::Z], 4, line);
        let ms = browser.until(complete);
        let alone = bytes / line.bytes_per_ms() + 2.0 * line.latency_ms;
        assert!(ms < alone * 1.1, "{ms} ms instead of {alone} ms");

        let steps: [fn(&mut View); 3] =
            [|view| view.focus.z += 1.0, |view| view.focus.z -= 1.0, |view| view.time += 1];
        for step in steps {
            let mut browser = Browser::new(info.clone(), &[Look::Z], 4, line);
            browser.until(complete);
            browser.run(browser.now + 4000.0);
            browser.set(step);
            assert_eq!(browser.until(complete), 0.0, "loaded ahead");
        }
    }
}

#[test]
fn a_slice_does_not_wait_for_a_stand_in_that_costs_more() {
    let info = scan();
    let (slice, coarse) = (bytes_of_a_slice(&info, 0), bytes_of_a_slice(&info, 2));
    assert!(slice < coarse);
    let mut browser = Browser::new(info, &[Look::Z], 1, HOME);
    let first = browser.until(covered);
    let alone = HOME.latency_ms + slice / HOME.bytes_per_ms();
    assert!(first < alone * 1.2 && complete(&browser.plan), "{first} ms instead of {alone} ms");
}

/// Nothing can be seen without all of the channels, so one way to the server has to do.
/// Two stores as people really have them: 64 slices in one chunk, and time points that share one.
/// The rest of a chunk must neither hold up the slice, nor cost a volume more than it did.
#[test]
fn a_slice_does_not_wait_for_the_rest_of_its_chunk() {
    let size = UVec3::new(512, 512, 134);
    let stack = source(size, VoxelType::U8, &[UVec3::ONE], |_| UVec3::new(512, 512, 64));
    let size = UVec3::new(1848, 1248, 1);
    let mut series = source(size, VoxelType::U16, &halved(5, UVec3::new(1, 1, 0)), |size| size);
    series.times = 61;
    for (level, times) in series.levels.iter_mut().zip([3, 14, 58, 61, 61]) {
        level.chunk.t = times;
    }
    let in_pieces = |whole: &SourceInfo| {
        let mut info = whole.clone();
        for level in &mut info.levels {
            level.container = Some(level.chunk);
            level.chunk = ChunkShape { z: 1, t: 1, ..level.chunk };
        }
        info
    };
    let time = |info: SourceInfo, look| Browser::new(info, &[look], 1, HOME).until(complete);
    for whole in [stack.clone(), series] {
        let [cut, whole] = [in_pieces(&whole), whole].map(|info| time(info, Look::Z));
        assert!(cut < whole / 4.0, "{cut} ms instead of {whole}");
    }
    let [cut, whole] = [in_pieces(&stack), stack].map(|info| time(info, Look::Volume));
    assert!(cut < whole * 1.1, "{cut} ms instead of {whole} for the volume");
}

#[test]
fn channels_from_a_distant_server_arrive_together() {
    let size = UVec3::new(800, 640, 24);
    let tiles = |s: UVec3| UVec3::new(s.x.min(256), s.y.min(256), 16);
    let mut info = source(size, VoxelType::U16, &halved(3, UVec3::new(1, 1, 0)), tiles);
    info.channels = vec![ChannelInfo::default(); 3];
    let line = Line { latency_ms: 200.0, mbit: 200.0 };
    let alone = line.latency_ms + bytes_of_a_slice(&info, 2) / line.bytes_per_ms();
    let first = Browser::new(info, &[Look::Z], 3, line).until(covered);
    assert!(first < alone * 1.1, "{first} ms instead of {alone} ms");
}

/// A tile fills the window of requests alone. Between two of them, the line must not be idle for
/// as long as a request takes to the server and back.
#[test]
fn large_tiles_follow_each_other_without_a_gap() {
    let size = UVec3::new(2048, 2048, 30);
    let tiles = |s: UVec3| UVec3::new(s.x.min(1024), s.y.min(1024), 1);
    let mut info = source(size, VoxelType::U16, &halved(3, UVec3::new(1, 1, 0)), tiles);
    info.channels = vec![ChannelInfo::default(); 2];
    let bytes = bytes_of_a_slice(&info, 0) + bytes_of_a_slice(&info, 2);
    for line in [HOME, Line { latency_ms: 200.0, mbit: 200.0 }] {
        let ms = Browser::new(info.clone(), &[Look::Z], 2, line).until(complete);
        let idle = ms - bytes / line.bytes_per_ms();
        assert!(idle < 5.0 * line.latency_ms, "{idle} of {ms} ms for eight tiles");
    }
}

/// The browser has kept the first time point. That says nothing about the line for the others.
#[test]
fn a_file_that_is_opened_again_is_there_at_once() {
    let size = UVec3::new(800, 640, 24);
    let tiles = |s: UVec3| UVec3::new(s.x.min(256), s.y.min(256), 16);
    let mut info = source(size, VoxelType::U16, &halved(3, UVec3::new(1, 1, 0)), tiles);
    info.channels = vec![ChannelInfo::default(); 3];
    info.times = 80;
    let mut browser = Browser::new(info, &[Look::Z], 3, HOME);
    browser.is_kept = |(_, [.., time])| *time == 0;
    let ms = browser.until(complete);
    assert!(ms < 200.0, "{ms} ms for 36 tiles");
    let mut most = 0.0_f64;
    for _ in 0..120 {
        browser.run(browser.now + FRAME);
        most = most.max(browser.transfers.iter().map(|transfer| transfer.bytes).sum());
    }
    assert!(most < 3e6, "{most} bytes on their way on a slow line");
}

#[test]
fn time_series_play_on_a_line_that_is_too_slow_for_them() {
    let mut browser = Browser::new(functional(), &FOUR_UP, 1, CAMPUS);
    browser.until(covered);
    let scrub = scrub(&mut browser, 100, |view, step| view.time = step);
    // A volume has 3.6 MB, and the line carries 2.5 MB between two steps.
    assert!(scrub.seen >= 50 && scrub.freeze < 500.0, "{scrub:?}");
}

#[test]
fn stacks_scrub_without_freezing() {
    let size = UVec3::new(924, 624, 80);
    let tiles = |_| UVec3::new(256, 256, 1);
    let mut info = source(size, VoxelType::U16, &halved(3, UVec3::new(1, 1, 0)), tiles);
    info.channels = vec![ChannelInfo::default(); 4];
    for line in [CAMPUS, HOME] {
        let mut browser = Browser::new(info.clone(), &[Look::Z], 4, line);
        browser.set(|view| view.focus.z = 0.0);
        browser.until(complete);
        // Nobody reacts faster than that.
        browser.run(browser.now + 300.0);
        let scrub = scrub(&mut browser, 60, |view, step| view.focus.z = f64::from(step));
        // After 250 ms the planner would give up the old slice, and show a coarse new one.
        assert!(scrub.seen >= 57 && scrub.freeze < 250.0, "{scrub:?}");
        assert!(scrub.up_to_date > 0.9, "{scrub:?}");
        assert_eq!(browser.repeated, 0, "blocks were loaded twice");
    }
}

/// 64 slices share their chunks. Those that begin the next ones are asked for before somebody who
/// drags gets there.
#[test]
fn a_drag_goes_on_where_other_chunks_begin() {
    let cubes = |_| UVec3::splat(64);
    let info = source(UVec3::splat(512), VoxelType::U16, &[UVec3::ONE], cubes);
    let mut browser = Browser::new(info.clone(), &[Look::Z], 1, GIGABIT);
    browser.set(|view| view.focus.z = 0.0);
    browser.until(complete);
    let drag = scrub_every(&mut browser, FRAME, 250, |view, step| view.focus.z = f64::from(step));
    // The line needs 290 ms for each layer of chunks, and there is one in 1024 ms.
    assert!(drag.freeze < 100.0 && drag.sharp > 0.9, "{drag:?}");

    // Four slices with every refresh, and all chunks are in the browser.
    let mut browser = Browser::new(info, &FOUR_UP, 1, HOME);
    browser.set(|view| view.focus.z = 0.0);
    browser.until(complete);
    let step = |view: &mut View, step: u32| view.focus.z = f64::from(4 * step);
    let drag = scrub_every(&mut browser, FRAME, 120, step);
    assert!(drag.freeze < 3.0 * FRAME && drag.sharp > 0.9, "{drag:?}");
}

/// The volume needs far more than the slices do. What it has on its way must stay little, or the
/// next slice shares the line with all of that.
#[test]
fn slices_scrub_beside_a_volume_that_is_still_loading() {
    for (mbit, latency_ms) in [(20.0, 30.0), (35.0, 30.0), (50.0, 50.0)] {
        let mut browser = Browser::new(scan(), &FOUR_UP, 1, Line { latency_ms, mbit });
        browser.set(|view| view.focus.z = 0.0);
        browser.until(covered);
        let scrub = scrub(&mut browser, 60, |view, step| view.focus.z = f64::from(step));
        assert!(scrub.freeze < 300.0 && scrub.seen >= 57, "{mbit} Mbit/s: {scrub:?}");
    }
}

/// The same while there is nothing to see of the volume. It is as empty at one slice as at the
/// other, so none of them waits for it.
#[test]
fn slices_scrub_beside_a_volume_that_is_still_empty() {
    for wait_ms in [0.0, 200.0, 500.0, 1000.0] {
        let mut browser = Browser::new(images(400), &FOUR_UP[..1], 1, HOME);
        browser.run(1000.0);
        browser.planner.set_stage(stage(&FOUR_UP));
        browser.run(1000.0 + wait_ms);
        let step = |view: &mut View, step: u32| view.focus.z = f64::from(step);
        let drag = scrub_every(&mut browser, FRAME, 250, step);
        assert!(!covered(&browser.plan), "the volume needs more than eight seconds");
        // A slice shares the line with a block of the volume, which has 64 times as much.
        assert!(drag.freeze < 1400.0 && drag.seen >= 120, "{wait_ms} ms: {drag:?}");
    }
}

/// On a line that needs longer for a volume than somebody for a step, the next one that is seen
/// has the line nearly for itself. Several of them would share it, and all come late.
#[test]
fn a_slow_line_carries_one_moment_after_the_other() {
    for (mbit, latency_ms) in [(20.0, 30.0), (35.0, 30.0), (50.0, 50.0)] {
        for wait_ms in [0.0, 300.0, 1000.0] {
            let line = Line { latency_ms, mbit };
            let mut browser = Browser::new(functional(), &FOUR_UP, 1, line);
            browser.until(covered);
            browser.run(browser.now + wait_ms);
            let scrub = scrub(&mut browser, 60, |view, step| view.time = step);
            let volume = 91.0 * 109.0 * 91.0 * 4.0 / line.bytes_per_ms() + latency_ms;
            assert!(scrub.freeze < 1.3 * volume, "{mbit} Mbit/s, {wait_ms} ms: {scrub:?}");
        }
    }
}

/// The same if the volume comes in portions beside the slices. The next moment waits for the last
/// of them.
#[test]
fn a_slow_line_carries_all_portions_of_a_moment_before_the_next() {
    let size = UVec3::new(512, 512, 100);
    let mut info = source(size, VoxelType::U16, &halved(2, UVec3::new(1, 1, 0)), |s| s.with_z(1));
    info.times = 40;
    for line in [HOME, Line { latency_ms: 30.0, mbit: 100.0 }] {
        let volume = 100.0 * bytes_of_a_slice(&info, 1) / line.bytes_per_ms() + line.latency_ms;
        for wait_ms in [0.0, 300.0, 1000.0] {
            let mut browser = Browser::new(info.clone(), &FOUR_UP, 1, line);
            browser.until(covered);
            browser.run(browser.now + wait_ms);
            let scrub = scrub(&mut browser, 38, |view, step| view.time = step);
            assert!(scrub.freeze < 1.5 * volume, "{volume} ms, {wait_ms} ms: {scrub:?}");
        }
    }
}

/// What nobody wants any more is cancelled after a while. On a line that needs longer than that
/// for what is on its way, every moment lost its last few parts, and nothing was ever seen.
#[test]
fn a_time_series_does_not_stand_still_because_answers_are_uneven() {
    for mbit in [100.0, 130.0, 160.0] {
        for latency_ms in [25.0, 55.0] {
            let line = Line { latency_ms, mbit };
            let mut browser = Browser::new(functional(), &FOUR_UP, 1, line);
            browser.is_uneven = true;
            browser.until(covered);
            let scrub = scrub(&mut browser, 60, |view, step| view.time = step);
            assert!(scrub.freeze < 1500.0, "{mbit} Mbit/s, {latency_ms} ms: {scrub:?}");
        }
    }
}

#[test]
fn a_fast_line_to_a_distant_server_is_used() {
    let size = UVec3::new(512, 512, 128);
    let info = source(size, VoxelType::U16, &[UVec3::ONE], |_| UVec3::splat(64));
    let bytes = size.as_dvec3().element_product() * 2.0;
    for latency_ms in [50.0, 150.0, 300.0] {
        let line = Line { latency_ms, mbit: 1000.0 };
        let mut browser = Browser::new(info.clone(), &[Look::Volume], 1, line);
        let ms = browser.until(complete);
        // One way for each time that what is on its way is doubled, and a few more because there
        // are never more than 24 requests.
        let most = bytes / line.bytes_per_ms() + 10.0 * latency_ms;
        assert!(ms < most, "{latency_ms} ms away: {ms} ms, not {most}");
    }
}

/// A stack without coarser levels, stored in such chunks. The server computes them, in boxes.
fn without_levels(size: UVec3, factors: &[UVec3], chunk: UVec3) -> SourceInfo {
    let boxes = |s| if s == size { chunk } else { UVec3::new(128, 128, 32) };
    let mut info = source(size, VoxelType::U16, factors, boxes);
    for level in &mut info.levels[1..] {
        level.computed = true;
    }
    info
}

/// Images of a microscope, each in one chunk.
fn stack(edge: u32, depth: u32) -> SourceInfo {
    let size = UVec3::new(edge, edge, depth);
    without_levels(size, &halved(4, UVec3::ONE), size.with_z(1))
}

/// The same with level 0 once more in chunks for slices across x and y.
fn with_flat_chunks(mut info: SourceInfo) -> SourceInfo {
    let flat = |axis: usize| {
        let mut edges = UVec3::splat(256);
        edges[axis] = 8;
        let UVec3 { x, y, z } = edges.min(info.size());
        Some(ChunkShape { x, y, z, c: 1, t: 1 })
    };
    info.levels[0].across = [flat(0), flat(1), None];
    info
}

/// The volume beside this image is cut from 64 whole images at a time, which takes seconds on any
/// line, and a slice across it from all of them.
#[test]
fn another_image_does_not_wait_for_a_large_block() {
    for (edge, depth) in [(1024, 192), (2048, 128)] {
        let info = stack(edge, depth);
        for line in [HOME, CAMPUS] {
            let alone = line.latency_ms + bytes_of_a_slice(&info, 0) / line.bytes_per_ms();
            for (connections, at) in [(HTTP_1, 1000.0), (HTTP_1, 9000.0), (HTTP_2, 4000.0)] {
                let browser = Browser::new(info.clone(), &FOUR_UP, 1, line);
                let mut browser = browser.with_workers(connections);
                browser.run(at);
                browser.set(|view| view.focus.z = 61.0);
                let sharp = browser.until(is_sharp);
                // Others keep a share of the line, and what is on its way comes first.
                let most = 2.5 * alone + 700.0;
                assert!(sharp < most, "{sharp} ms instead of {alone} ms, at {at} ms");
            }
        }
    }
}

/// Its cubes bring 63 others as well, which takes seconds. Slices along the other axes are cut from
/// cubes of their own, and would double that if they had the line at the same time.
#[test]
fn a_slice_of_small_cubes_is_sharp_before_those_beside_it() {
    for voxel in [VoxelType::U16, VoxelType::F32] {
        let size = UVec3::splat(512);
        let info = source(size, voxel, &halved(4, UVec3::ONE), |_| UVec3::splat(64));
        let alone = bytes_of_a_slice(&info, 0) / HOME.bytes_per_ms();
        for connections in [HTTP_1, HTTP_2] {
            let browser = Browser::new(info.clone(), &FOUR_UP, 1, HOME);
            let sharp = browser.with_workers(connections).until(is_sharp);
            assert!(sharp < 1.4 * alone, "{sharp} ms instead of {alone} ms");
        }
    }
}

/// The first pictures along the other axes need a piece of every image, which takes 14 to 18
/// seconds here. Another image does not wait for them, and they come hardly later for it. They
/// do so, too, if somebody goes from image to image all the while.
#[test]
fn an_image_and_the_first_pictures_beside_it_do_not_wait_for_each_other() {
    for connections in [HTTP_1, HTTP_2] {
        let open = || Browser::new(images(600), &FOUR_UP, 1, HOME).with_workers(connections);
        let alone = open().until(covered);
        for part in [0.1, 0.5, 0.9] {
            let mut browser = open();
            browser.run(part * alone);
            browser.set(|view| view.focus.z = 61.0);
            let sharp = browser.until(is_sharp);
            assert!(sharp < 4000.0, "{sharp} ms, after {part} of {alone} ms");
            browser.until(covered);
            assert!(browser.now < alone * 1.03, "{} ms instead of {alone} ms", browser.now);
        }
        let mut browser = open();
        while !covered(&browser.plan) {
            assert!(browser.now < alone * 1.05, "nothing after {} ms, {alone} ms", browser.now);
            browser.set(|view| view.focus.z += 1.0);
            browser.run(browser.now + 450.0);
        }
    }
}

/// Blocks that leave room for others still have the whole line if there are no others, and
/// nothing is loaded twice for somebody who goes on.
#[test]
fn the_volume_is_there_as_soon_as_the_line_allows() {
    let info = stack(1024, 128);
    for (line, connections) in [(HOME, HTTP_1), (HOME, HTTP_2), (CAMPUS, HTTP_1)] {
        let mut browser = Browser::new(info.clone(), &FOUR_UP, 1, line).with_workers(connections);
        browser.run(3000.0);
        browser.set(|view| view.focus.z = 61.0);
        browser.until(complete);
        let alone = bytes_that_came(&browser) / line.bytes_per_ms();
        assert!(browser.now < alone * 1.05, "{} ms instead of {alone} ms", browser.now);
        assert_eq!(browser.repeated, 0);
    }
}

/// Megabytes that a hard disk reads in a second, and a fast one if what it reads is unpacked.
const DISKS: [f64; 2] = [150.0, 1000.0];
/// How most microscopes store an image.
const TILES: UVec3 = UVec3::new(512, 512, 1);

/// How long each viewport shows nothing, if the document says which levels the server computes, and
/// if it does not.
fn wait_for(info: &SourceInfo, looks: &[Look], line: Line, disk: f64) -> [Vec<f64>; 2] {
    [true, false].map(|is_said| {
        let mut info = info.clone();
        for level in &mut info.levels[1..] {
            level.computed = is_said;
        }
        let mut browser = Browser::new(info, looks, 1, line);
        browser.disk = Some(disk * 1000.0);
        let mut seen = vec![f64::NAN; looks.len()];
        while seen.iter().any(|ms| ms.is_nan()) {
            browser.run(browser.now + FRAME);
            for (ms, viewport) in seen.iter_mut().zip(&browser.plan.report.viewports) {
                if ms.is_nan() && viewport.state != State::Loading {
                    *ms = browser.now;
                }
            }
        }
        seen
    })
}

/// It computes the coarsest one from the whole volume, and one slice is a small part of that.
#[test]
fn the_first_slice_does_not_wait_for_a_level_that_is_computed() {
    for (size, levels, chunk) in [
        (UVec3::new(2048, 2048, 160), 5, TILES),
        // The server cuts the planes of a NIfTI file into parts of 1 MiB.
        (UVec3::new(1024, 1024, 650), 4, UVec3::new(1024, 512, 1)),
    ] {
        let info = without_levels(size, &halved(levels, UVec3::ONE), chunk);
        for (line, disk) in [(HOME, DISKS[0]), (GIGABIT, DISKS[0]), (GIGABIT, DISKS[1])] {
            let [said, unsaid] = wait_for(&info, &[Look::Z], line, disk);
            let alone = bytes_of_a_slice(&info, 0) / line.bytes_per_ms();
            assert!(said[0] < 2.0 * alone + 250.0, "{said:?} ms, not {unsaid:?} or {alone}");
        }
    }
}

/// Two channels have more first parts than a phone has requests, and those of a deep stack are more
/// than a portion.
#[test]
fn a_slice_does_not_wait_because_the_server_has_much_to_compute() {
    for (limits, depth) in [(PHONE, 100), (COMPUTER, 1000)] {
        let size = UVec3::new(1024, 1024, depth);
        let mut info = without_levels(size, &halved(4, UVec3::ONE), TILES);
        info.channels = vec![ChannelInfo::default(); 2];
        let mut browser = Browser::within(limits, info, &FOUR_UP, 2, GIGABIT);
        browser.disk = Some(DISKS[0] * 1000.0);
        let first = browser.until(is_there);
        browser.set(|view| view.focus.z += 7.0);
        let next = browser.until(is_sharp);
        assert!(first.max(next) < 1000.0, "{depth} slices: {first} ms, and then {next} ms");
    }
}

/// All viewports wait for the first parts that the server computes. What it reads beside them
/// hardly holds them up.
#[test]
fn the_others_do_not_wait_longer_because_of_the_first_slice() {
    for (size, levels) in [
        (UVec3::new(2048, 2048, 160), 5),
        (UVec3::new(1024, 1024, 650), 4),
        (UVec3::new(4096, 4096, 60), 6),
    ] {
        let info = without_levels(size, &halved(levels, UVec3::ONE), TILES);
        let flat = with_flat_chunks(info.clone());
        for (info, line) in [(&info, HOME), (&info, GIGABIT), (&flat, GIGABIT)] {
            for disk in DISKS {
                let [said, unsaid] = wait_for(info, &FOUR_UP, line, disk);
                let last = |seen: &[f64]| seen.iter().copied().fold(0.0, f64::max);
                assert!(last(&said) < last(&unsaid) + 100.0, "{said:?} ms, not {unsaid:?}");
            }
        }
    }
}

/// Microscopes take fewer slices than they could, so the levels keep all of them. A box holds many,
/// and one of them is more to load than the same one from the file.
fn thick() -> SourceInfo {
    let factors = [(1, 1), (2, 1), (4, 1), (8, 2), (16, 4)].map(|(x, z)| UVec3::new(x, x, z));
    without_levels(UVec3::new(2048, 2048, 60), &factors, TILES)
}

#[test]
fn a_thick_slice_comes_from_the_file() {
    let info = thick();
    let mut browser = Browser::new(info.clone(), &[Look::Z], 1, HOME);
    browser.until(is_sharp);
    let bytes = bytes_that_came(&browser);
    let least = bytes_of_a_slice(&info, 0) + bytes_of_a_slice(&info, 4);
    assert!(bytes <= least, "{bytes} bytes instead of {least}");
}

/// Beside the other pictures, the line brings a slice from the file in more than half a second.
/// Whoever goes on before that would hardly see a sharp one, but a box brings the next ones, too.
#[test]
fn whoever_goes_on_through_thick_slices_sees_sharp_ones() {
    let mut browser = Browser::new(thick(), &FOUR_UP, 1, CAMPUS);
    browser.set(|view| view.focus.z = 0.0);
    browser.until(is_sharp);
    let is_sharp_at = |z: u32| {
        browser.set(|view| view.focus.z = f64::from(z));
        browser.run(browser.now + 500.0);
        is_sharp(&browser.plan)
    };
    let sharp = (1..60).map(is_sharp_at).filter(|is_sharp| *is_sharp).count();
    assert!(sharp > 40, "{sharp} of 59 slices were sharp");
}

/// Level 0 of a slice takes more memory than the boxes that it is shown from once they are there.
/// If that decided how fine the volume is, the two would push each other out for ever.
#[test]
fn slices_and_a_volume_that_hardly_fit_come_to_rest() {
    let factors = [(1, 1), (2, 1), (4, 1), (8, 1), (16, 2), (32, 4)];
    let factors = factors.map(|(edge, z)| UVec3::new(edge, edge, z));
    let mut info = without_levels(UVec3::new(4096, 4096, 50), &factors, TILES);
    info.channels = vec![ChannelInfo::default(); 3];
    let mut browser = Browser::new(info, &FOUR_UP, 3, GIGABIT);
    let size = UVec2::new(4320, 2700);
    browser.planner.set_stage(Stage { size, pixel_ratio: 3.0, ..stage(&FOUR_UP) });
    browser.until(complete);
    assert_eq!(browser.repeated, 0);
}

/// Slices that somebody has passed stay in the texture while there is room. The pages that the
/// volume will need are left to it, or it would push out what is on screen.
#[test]
fn a_sharp_slice_stays_sharp_while_the_volume_arrives() {
    let size = UVec3::new(2048, 2048, 368);
    let info = source(size, VoxelType::U16, &halved(4, UVec3::ONE), |_| UVec3::splat(64));
    let mut browser = Browser::new(info, &FOUR_UP, 1, CAMPUS);
    for step in 1..=8 {
        browser.set(|view| view.focus.z = 41.0 * f64::from(step));
        browser.run(browser.now + 300.0);
    }
    browser.until(is_sharp);
    while !complete(&browser.plan) {
        browser.run(browser.now + FRAME);
        assert!(is_sharp(&browser.plan), "coarse again after {} ms", browser.now);
    }
}

/// The bytes of all chunks that have arrived.
fn bytes_that_came(browser: &Browser) -> f64 {
    let samples: u64 = browser.cache.iter().map(|&chunk| browser.samples(chunk)).sum();
    samples as f64 * browser.planner.source().unwrap().voxel.size() as f64
}

/// The slices across x and y need a piece of each of the 300 images, which have 630 MB.
#[test]
fn a_phone_loads_a_quarter_of_a_large_stack_for_slices() {
    let size = UVec3::new(1024, 1024, 300);
    let boxes = |s: UVec3| if s == size { s.with_z(1) } else { UVec3::new(128, 128, 32) };
    let info = source(size, VoxelType::U16, &halved(4, UVec3::ONE), boxes);
    let mut browser = Browser::within(PHONE, info, &FOUR_UP, 1, HOME);
    browser.until(complete);
    let bytes = bytes_that_came(&browser);
    assert!(bytes < 160e6, "{bytes} bytes");
}

/// A branch goes from corner to corner, and nothing else is there. All bricks of the level that is
/// shown would need four times the memory.
#[test]
fn an_empty_volume_is_sharp_almost_as_soon_as_its_full_blocks_arrive() {
    let size = UVec3::splat(2048);
    let info = source(size, VoxelType::U16, &halved(5, UVec3::ONE), |_| UVec3::splat(128));
    let mut browser = Browser::new(info, &[Look::Volume], 1, HOME);
    browser.is_empty = |(_, [x, y, z, ..])| x != y || y != z;
    let ms = browser.until(complete);
    assert_eq!(browser.plan.report.viewports[0].detail.level, 1);
    let full = browser.cache.iter().filter(|chunk| !(browser.is_empty)(chunk)).count();
    let alone = full as f64 * 128.0_f64.powi(3) * 2.0 / HOME.bytes_per_ms();
    assert!(ms < 1.2 * alone, "{ms} ms, and {alone} ms for {full} of {}", browser.cache.len());
}

/// Runs until everything is there but the finer level of a volume, which is the last viewport,
/// and `ms` longer.
fn until_only_the_finer_level_is_missing(browser: &mut Browser, ms: f64) {
    browser.until(|plan| {
        let Some((volume, slices)) = plan.report.viewports.split_last() else { return false };
        slices.iter().all(|slice| slice.state == State::Complete) && volume.detail.level == 0
    });
    browser.run(browser.now + ms);
}

/// How long it takes until a slice so many further is complete, while a volume beside it gets
/// finer.
fn slice_beside_a_volume_that_gets_finer(steps: i32) -> f64 {
    let planes = |size: UVec3| UVec3::new(256, 256, 1).min(size);
    let info = source(UVec3::splat(1024), VoxelType::U16, &halved(4, UVec3::ONE), planes);
    let mut browser = Browser::new(info, &FOUR_UP, 1, HOME);
    browser.is_empty = |(level, [x, y, z, ..])| x != y || *x != ((z * 4) >> (10 - level)) >> level;
    until_only_the_finer_level_is_missing(&mut browser, 1000.0);
    browser.set(|view| view.focus.z -= f64::from(steps));
    browser.until(|Plan { report, .. }| {
        report.shown.slices.z == 512 - steps && report.viewports[0].state == State::Complete
    })
}

#[test]
fn the_next_slice_does_not_wait_for_a_volume_that_gets_finer() {
    let ms = slice_beside_a_volume_that_gets_finer(1);
    assert!(ms < 5.0 * FRAME, "{ms} ms");
}

/// Without a finer level it takes nearly as long: the line looks faster than it is after many
/// empty chunks.
#[test]
fn a_slice_far_away_hardly_waits_for_a_volume_that_gets_finer() {
    let ms = slice_beside_a_volume_that_gets_finer(300);
    assert!(ms < 6000.0, "{ms} ms");
}

/// In how many percent of the frames something is so while somebody plays a mostly empty volume,
/// one time point each second.
fn plays(looks: &[Look], is_so: impl Fn(&Plan) -> bool) -> usize {
    let chunks = |_| UVec3::splat(64);
    let mut info = source(UVec3::splat(1024), VoxelType::U16, &halved(4, UVec3::ONE), chunks);
    info.times = 30;
    let mut browser = Browser::new(info, looks, 1, GIGABIT);
    browser.is_empty = |(_, [x, y, z, ..])| x.abs_diff(*y) > 1 || y.abs_diff(*z) > 1;
    until_only_the_finer_level_is_missing(&mut browser, 2000.0);
    let (mut frames, mut count) = (0, 0);
    for time in 1..=8 {
        browser.set(|view| view.time = time);
        let end = browser.now + 1000.0;
        while browser.now < end {
            browser.run((browser.now + FRAME).min(end));
            let plan = &browser.plan;
            frames += 1;
            count += usize::from(plan.report.shown.time == time && is_so(plan));
        }
    }
    count * 100 / frames
}

#[test]
fn slices_of_the_next_time_point_do_not_wait_for_a_volume_that_gets_finer() {
    let percent = plays(&FOUR_UP, |plan| {
        let slices = plan.report.viewports.iter().take(3);
        slices.clone().all(|slice| slice.state == State::Complete)
    });
    assert!(percent >= 97, "{percent} %");
}

/// Level 1 is what fits if nothing is known about the volume.
#[test]
fn a_mostly_empty_volume_plays_as_sharp_as_a_full_one() {
    let percent = plays(&[Look::Volume], |plan| {
        let pass = &plan.frame.passes[0];
        pass.windows.iter().filter(|window| window.level <= 1).any(|window| {
            let entries = window.first as usize..(window.first + window.stride()) as usize;
            pass.pages[entries].iter().all(|entry| entry.page() != Page::Unmapped)
        })
    });
    assert!(percent >= 80, "{percent} %");
}

#[path = "slow_lines/across.rs"]
mod across;
#[path = "slow_lines/playing.rs"]
mod playing;
