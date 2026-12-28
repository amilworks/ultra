//! See the [crate] documentation.

use std::{
    collections::{HashMap, VecDeque},
    fmt,
    sync::Arc,
};

use lens_core::{
    BrickStats, Failure, SourceError, SourceInfo,
    view::{Camera, ChannelView, Gesture, Stage, View, VolumeMode},
};
use lens_gpu::{Preparation, Reading, Renderer, Target};
use lens_plan::{
    Job, JobId, Limits, Moment, Planner, Report, State, ViewportReport,
    frame::Frame,
    pacing::{Pacing, Stroke},
};

use crate::{ahead::Ahead, stopwatch::Stopwatch};

/// Milliseconds since some fixed moment.
#[derive(Clone)]
pub struct Clock(Arc<dyn Fn() -> f64 + Send + Sync>);

impl Clock {
    /// A clock that asks this function.
    pub fn new(now: impl Fn() -> f64 + Send + Sync + 'static) -> Self {
        Self(Arc::new(now))
    }

    fn now(&self) -> f64 {
        (self.0)()
    }
}

impl fmt::Debug for Clock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Clock")
    }
}

/// The samples of a block, wherever they are. In a browser they stay outside the
/// WebAssembly memory, which never shrinks, until their turn comes.
pub trait BlockData {
    /// Copies the bytes from `start` on into `out`. Returns `false` if there are too few.
    fn copy(&self, start: usize, out: &mut [u8]) -> bool;
}

impl BlockData for Vec<u8> {
    fn copy(&self, start: usize, out: &mut [u8]) -> bool {
        let part = start.checked_add(out.len()).and_then(|end| self.get(start..end));
        if let Some(part) = part {
            out.copy_from_slice(part);
        }
        part.is_some()
    }
}

struct Arrived {
    job: JobId,
    stats: Vec<BrickStats>,
    data: Box<dyn BlockData>,
}

impl fmt::Debug for Arrived {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Arrived").field("job", &self.job).finish_non_exhaustive()
    }
}

/// What to do after a tick.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tick {
    /// Requests to start, the most urgent first.
    pub start: Vec<Job>,
    /// Requests to cancel.
    pub cancel: Vec<JobId>,
    /// What is on screen now, if that has changed.
    pub report: Option<Report>,
    /// Whether the canvas has to be drawn. Call [`Engine::show`].
    pub show: bool,
    /// When to call [`Engine::tick`] again even if nothing happens until then. A time that
    /// has passed means: at the next refresh of the screen. `None` means that the engine
    /// has nothing to do.
    pub wake: Option<f64>,
}

/// Milliseconds per tick for copying bricks to the GPU.
const UPLOAD_MS: f64 = 3.0;

/// So long the canvas keeps the picture of a source that was left. If it stayed for longer, it would
/// be taken for the picture that somebody waits for.
const HOLD_MS: f64 = 250.0;

/// While the canvas keeps the picture of a source that was left.
#[derive(Debug)]
struct Hold {
    until: f64,
    /// Whether the host has said what it wants to see of the next source. Before that, the engine
    /// draws something that suits any source.
    has_view: bool,
}

/// What a viewport shows of a moment: the time point, and the slice if it shows one.
type Picture = (u32, Option<i32>);

fn picture_of(viewport: &ViewportReport, Moment { time, slices }: Moment) -> Picture {
    let slice = match &viewport.camera {
        Camera::Plane(camera) => Some(slices[camera.normal.index()]),
        Camera::Volume(_) => None,
    };
    (time, slice)
}

/// The engine. See the [crate] documentation.
#[derive(Debug)]
pub struct Engine {
    clock: Clock,
    planner: Planner,
    pacing: Pacing,
    renderer: Renderer,
    stopwatch: Stopwatch,
    /// Requests that have not been answered.
    jobs: HashMap<JobId, Job>,
    /// Blocks that wait for their turn to be copied.
    arrived: VecDeque<Arrived>,
    cancelled: Vec<JobId>,
    /// What is on the canvas.
    frame: Frame,
    /// Whether something has happened that calls for a new plan.
    changed: bool,
    /// Whether programs may be missing that will be needed soon.
    unprepared: bool,
    /// Whether a picture waits for its program.
    held_up: bool,
    /// Whether something has been drawn since the GPU was last seen to draw.
    unproven: bool,
    ahead: Ahead,
    /// When to plan again although nothing has happened.
    plan_at: Option<f64>,
    hold: Option<Hold>,
    /// What there is of each viewport on the canvas.
    seen: HashMap<u32, Picture>,
    /// What the last plan says.
    planned: Report,
    /// What the host was told last.
    told: Report,
    brick: Vec<u8>,
}

impl Engine {
    /// An engine with nothing to show.
    ///
    /// When the renderer's device is lost, or the engine stops for any other reason, make a
    /// new one. The same source, view and cameras give the same picture.
    #[must_use]
    pub fn new(limits: Limits, clock: Clock, renderer: Renderer) -> Self {
        Self {
            clock,
            planner: Planner::new(limits),
            pacing: Pacing::new(renderer.gpu().caps().software),
            renderer,
            stopwatch: Stopwatch::default(),
            jobs: HashMap::new(),
            arrived: VecDeque::new(),
            cancelled: Vec::new(),
            frame: Frame::default(),
            changed: false,
            unprepared: false,
            held_up: false,
            unproven: false,
            ahead: Ahead::default(),
            plan_at: None,
            hold: None,
            seen: HashMap::new(),
            planned: Report::default(),
            told: Report::default(),
            brick: Vec::new(),
        }
    }

    /// The renderer.
    #[must_use]
    pub fn renderer(&self) -> &Renderer {
        &self.renderer
    }

    /// Forgets the source, with its view and its cameras, and empties the viewports.
    pub fn close(&mut self) {
        self.hold = None;
        self.forget();
    }

    /// Forgets the source like [`Self::close`], but its picture stays on the canvas until there is
    /// something to see of the next one in every viewport, and for a quarter of a second at most.
    /// This is for a host that goes from one picture of a file to the next.
    pub fn leave(&mut self) {
        // Whoever goes on before the next picture is there does not keep the first one for longer.
        let until = self.hold.as_ref().map(|hold| hold.until);
        let until = until.unwrap_or_else(|| self.clock.now() + HOLD_MS);
        self.hold = Some(Hold { until, has_view: false });
        self.forget();
    }

    /// Lets the source go, with everything that was asked for it and the view of it.
    fn forget(&mut self) {
        if let Some(hold) = &mut self.hold {
            hold.has_view = false;
        }
        // These are the requests of the planner.
        self.cancelled.extend(self.jobs.drain().map(|(id, _)| id));
        self.cancelled.sort_unstable();
        self.arrived.clear();
        self.pacing.want(&[], self.clock.now());
        self.frame = Frame::default();
        self.planned = Report::default();
        self.planner.close();
        self.renderer.clear();
        self.changed = true;
    }

    /// Closes the source and shows another one. Until [`Self::set_view`] is called, a view is
    /// shown that suits any source. A picture that was kept by [`Self::leave`] stays.
    ///
    /// # Errors
    /// When the description contradicts itself. The engine then shows nothing.
    pub fn open(&mut self, source: SourceInfo) -> Result<(), SourceError> {
        self.forget();
        self.planner.open(source).map(|_| ())
    }

    /// Changes what is shown.
    pub fn set_view(&mut self, view: &View) {
        self.planner.set_view(view);
        if let Some(hold) = &mut self.hold {
            hold.has_view = self.planner.source().is_some();
        }
        self.changed = true;
    }

    /// The canvas and its viewports. A canvas larger than the GPU can draw gets fewer
    /// pixels; [`Self::stage`] has the result.
    pub fn set_stage(&mut self, mut stage: Stage) {
        let edge = f64::from(self.renderer.gpu().caps().texture_edge);
        let shrink = edge / f64::from(stage.size.max_element().max(1));
        if shrink < 1.0 {
            stage.size = (stage.size.as_dvec2() * shrink).floor().as_uvec2();
            stage.pixel_ratio *= shrink;
        }
        self.planner.set_stage(stage);
        self.changed = true;
    }

    /// The canvas and its viewports.
    #[must_use]
    pub fn stage(&self) -> &Stage {
        self.planner.stage()
    }

    /// Moves the camera of a viewport.
    pub fn gesture(&mut self, viewport: u32, gesture: Gesture) {
        self.planner.gesture(viewport, gesture);
        self.changed = true;
    }

    /// Tries every failed request again.
    pub fn retry(&mut self) {
        self.planner.retry();
        self.changed = true;
    }

    /// What the server has sent for a request: chunks with so many samples, and nothing for those
    /// that were in a cache. The quickest of its answers began after this time. A host that knows
    /// it says so before it hands over the block, and gets as many requests as the line needs.
    pub fn sent(&mut self, job: JobId, samples: u64, after_ms: Option<f64>) {
        self.planner.sent(job, samples, after_ms);
    }

    /// Whoever makes the blocks is at work. A host says so now and then as long as that takes. After
    /// half a minute without a word, the requests count as failed.
    pub fn alive(&mut self) {
        self.planner.alive(self.clock.now());
    }

    /// A block has arrived. `stats` has one entry for every brick of the block, in the
    /// order of [`lens_core::BlockShape::bricks_of`]. `data` has the samples of those that
    /// need memory, one brick after the other.
    pub fn block_arrived(&mut self, job: JobId, stats: Vec<BrickStats>, data: Box<dyn BlockData>) {
        self.arrived.push_back(Arrived { job, stats, data });
    }

    /// A request has failed.
    pub fn block_failed(&mut self, job: JobId, failure: Failure) {
        if self.jobs.remove(&job).is_some() {
            self.planner.failed(job, failure, self.clock.now());
            self.changed = true;
        }
    }

    /// Lets the GPU report finished work. Only `WebGL2` needs calls between ticks, and only
    /// while this returns `true`.
    pub fn poll(&mut self) -> bool {
        self.renderer.gpu().poll();
        self.stopwatch.is_running()
    }

    /// Says that the thread is free after a tick, and hears what the GPU reports. A browser may
    /// have let it wait for the GPU. Without this call nobody knows, and long rounds look short.
    pub fn listen(&mut self) {
        self.stopwatch.listen(self.clock.now());
    }

    /// Says whether somebody waits for the exact pictures, as for a capture. They are then drawn as
    /// soon as possible, and not only after nothing has moved for a while.
    pub fn hurry(&mut self, is_waited_for: bool) {
        self.pacing.hurry(is_waited_for);
    }

    /// Does what is to be done now: copies blocks, plans, draws.
    pub fn tick(&mut self) -> Tick {
        let now = self.clock.now();
        self.poll();
        for (round, ms) in self.stopwatch.take() {
            self.pacing.measured(round, ms);
        }
        self.copy_arrived(now);

        let mut tick = Tick { cancel: std::mem::take(&mut self.cancelled), ..Tick::default() };
        if self.changed || self.plan_at.is_some_and(|at| at <= now) {
            self.changed = false;
            tick.show = self.plan(now, &mut tick);
        }
        // A compiler that has to be waited for can take longer than the answers to the first
        // requests, so those leave before it is needed.
        if tick.start.is_empty() || !self.renderer.is_cold() {
            tick.show |= self.draw(now);
        }
        // Some browsers compile one program after the other, so what is needed now comes first.
        let is_idle = tick.start.is_empty() && !self.stopwatch.is_running();
        let is_free = is_idle || !self.renderer.waits_for_compiler();
        if self.unprepared && !self.held_up && is_free {
            self.unprepared = self.prepare();
        }

        // At rest the GPU has to show that it still draws. Until then no picture is called exact
        // that was not before.
        let is_done = self.pacing.wake(now).is_none() && !self.stopwatch.is_running();
        if self.unproven && is_done {
            self.unproven = false;
            self.renderer.check();
        }
        let is_checking = self.renderer.is_checking();
        let mut report = self.planned.clone();
        let mut is_behind = false;
        for viewport in &mut report.viewports {
            let was_exact = |told: &ViewportReport| told.id == viewport.id && told.exact;
            let is_proven = !self.unproven && !is_checking;
            viewport.exact &= self.pacing.is_exact(viewport.id)
                && (is_proven || self.told.viewports.iter().any(was_exact));
            if self.pacing.is_blank(viewport.id) {
                // Its samples may be there, but not the program that draws them.
                viewport.state = State::Loading;
                self.seen.remove(&viewport.id);
            }
            let picture = picture_of(viewport, report.shown);
            if self.pacing.is_drawn(viewport.id) {
                self.seen.insert(viewport.id, picture);
            }
            is_behind |= self.seen.get(&viewport.id).is_some_and(|seen| *seen != picture);
        }
        if is_behind {
            // The GPU is busy, or a program is missing. What was reported before is still there.
            report.shown = self.told.shown;
        }
        if let Some(hold) = &self.hold {
            let is_drawn = |viewport: &ViewportReport| viewport.state != State::Loading;
            let is_there = hold.has_view && report.viewports.iter().all(is_drawn);
            tick.show = is_there || hold.until <= now;
            if tick.show {
                self.hold = None;
            }
        }
        report.keeps_picture = self.hold.is_some();
        if report != self.told {
            self.told = report.clone();
            tick.report = Some(report);
        }
        let is_busy = self.changed
            || self.unprepared
            || !self.arrived.is_empty()
            || self.stopwatch.is_running();
        let held_until = self.hold.as_ref().map(|hold| hold.until);
        let times = [self.pacing.wake(now), self.plan_at, held_until, is_busy.then_some(now)];
        let next = times.into_iter().flatten().reduce(f64::min);
        // While samples are on their way there is always another plan to come.
        let ahead = if next.is_none() {
            self.look_ahead(now, !is_checking)
        } else {
            self.ahead.interrupt(!is_checking);
            None
        };
        let checked = self.renderer.is_checking().then_some(now);
        tick.wake = [next, checked, ahead].into_iter().flatten().reduce(f64::min);
        tick
    }

    /// Begins the programs of what somebody may choose next. Returns when to look again.
    fn look_ahead(&mut self, now: f64, is_drawn: bool) -> Option<f64> {
        let Self { planner, pacing, renderer, ahead, .. } = self;
        // Masks are seen from outside. Where nothing else is shown nobody can choose a projection.
        let is_mask = |channel: &ChannelView| channel.window.is_some_and(|it| it.width() == 0.0);
        if planner.view()?.channels.iter().all(is_mask) {
            return None;
        }
        let modes = VolumeMode::of(planner.source()?);
        while renderer.may_begin()
            && let Some(pass) = pacing.later(modes, ahead.place() / Renderer::PROGRAMS)
        {
            let calm_at = ahead.calm_at(now)?;
            if calm_at > now {
                return Some(calm_at);
            }
            if renderer.begin(&pass, ahead.place() % Renderer::PROGRAMS) {
                let (at, is_due) = ahead.wait(now, is_drawn);
                if is_due {
                    renderer.check();
                }
                return Some(at);
            }
            ahead.go_on();
        }
        None
    }

    /// Copies blocks to the GPU, at least one, until the time for it is used up.
    fn copy_arrived(&mut self, start: f64) {
        while let Some(Arrived { job, stats, data }) = self.arrived.pop_front() {
            // A block that was cancelled on its last metres is not wanted any more.
            let Some(job) = self.jobs.remove(&job) else { continue };
            let bricks = block_bricks(self.planner.source(), &job, &stats);
            let size = brick_bytes(self.planner.source(), &job);
            let places = self.planner.arrived(&job, &bricks, start);
            let mut at = 0;
            for ((_, stats), place) in bricks.iter().zip(places) {
                if !stats.is_stored() {
                    continue;
                }
                if let Some(origin) = place {
                    self.brick.resize(size, 0);
                    if data.copy(at, &mut self.brick) {
                        self.renderer.upload(origin, job.request.brick, &mut self.brick);
                    }
                }
                at += size;
            }
            self.changed = true;
            if self.clock.now() - start > UPLOAD_MS {
                break;
            }
        }
    }

    /// Plans again. Returns whether the canvas has changed apart from its pictures.
    fn plan(&mut self, now: f64, tick: &mut Tick) -> bool {
        let mut plan = self.planner.plan(now);
        if let Some(spec) = plan.atlas {
            self.renderer.create_atlas(spec);
        }
        self.plan_at = plan.wake;
        for id in &plan.cancel {
            self.jobs.remove(id);
        }
        tick.cancel.append(&mut plan.cancel);
        self.jobs.extend(plan.start.iter().map(|job| (job.id, *job)));
        tick.start = plan.start;
        self.planned = plan.report;

        let frame = plan.frame;
        self.pacing.want(&frame.passes, now);
        self.unprepared = !frame.passes.is_empty();
        let furniture = |frame: &Frame| {
            let pictures: Vec<_> = frame.passes.iter().map(|pass| pass.id).collect();
            (frame.size, frame.background, pictures)
        };
        let same = furniture(&self.frame) == furniture(&frame)
            && self.frame.grounds == frame.grounds
            && self.frame.lines == frame.lines;
        self.frame = frame;
        !same
    }

    /// Compiles programs for the pictures that will be drawn soon, one picture at a time.
    /// Returns whether some may still be missing.
    fn prepare(&mut self) -> bool {
        let Self { pacing, renderer, .. } = self;
        pacing.likely().any(|pass| renderer.prepare(&pass) != Preparation::Ready)
    }

    /// Draws what is due. Returns whether a picture on screen has changed.
    fn draw(&mut self, now: f64) -> bool {
        let Self { renderer, held_up, .. } = self;
        *held_up = false;
        // A viewport keeps what it shows until its program is there.
        let is_ready = |pass: &_| {
            let is_there = renderer.prepare(pass) != Preparation::Compiling;
            *held_up |= !is_there;
            is_there
        };
        let Some((round, strokes)) = self.pacing.next(now, is_ready) else { return false };
        // What this tick has done until now, such as copying blocks, is no work of the GPU.
        let given = self.clock.now();
        let (report, clock) = (self.stopwatch.start(round, given), self.clock.clone());
        let report = move || report(clock.now());
        self.renderer.when_done(report.clone());
        for (stroke, pass) in &strokes {
            self.renderer.draw(stroke, pass);
        }
        self.renderer.when_done(report);
        self.unproven = true;
        let is_seen =
            |stroke: &_| matches!(stroke, Stroke::Whole(_) | Stroke::Piece { last: true, .. });
        strokes.iter().any(|(stroke, _)| is_seen(stroke))
    }

    /// Puts the present pictures on the canvas.
    pub fn show(&mut self, target: Target<'_>) {
        self.renderer.show(&self.frame, target);
    }

    /// Reads the present canvas back. `None` when there is nothing to show.
    pub fn capture(&mut self) -> Option<Reading> {
        (!self.frame.passes.is_empty()).then(|| self.renderer.capture(&self.frame))
    }
}

/// Pairs the bricks of a block with what is known about them.
fn block_bricks(
    source: Option<&SourceInfo>,
    job: &Job,
    stats: &[BrickStats],
) -> Vec<(lens_core::BrickKey, BrickStats)> {
    let key = job.request.key;
    let Some((source, level)) =
        source.and_then(|source| Some((source, source.levels.get(key.level as usize)?)))
    else {
        return Vec::new();
    };
    let channels = u32::try_from(source.channels.len()).unwrap_or(u32::MAX);
    let grid = job.request.brick.grid(level.geometry.size);
    job.request
        .shape
        .bricks_of(key, grid, channels, source.times)
        .zip(stats.iter().copied())
        .collect()
}

fn brick_bytes(source: Option<&SourceInfo>, job: &Job) -> usize {
    source
        .and_then(|source| usize::try_from(job.request.brick.bytes(source.voxel)).ok())
        .unwrap_or(0)
}
