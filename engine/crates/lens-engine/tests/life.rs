//! The engine with a host: from an empty canvas to a picture at rest.
#![expect(clippy::unwrap_used, reason = "tests")]

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use lens_core::{
    VoxelType, Window,
    glam::{DVec3, IVec3, UVec2, UVec3, uvec3},
    picture::Picture,
    view::{Gesture, Look, Playing, Stage, View, Viewport, VolumeMode},
};
use lens_engine::{
    BlockData, Clock, Compiler, Engine, Failure, Gpu, Job, Limits, LoadLimits, Renderer, Report,
    State, Tick,
};
use lens_testkit::{Phantom, Recipe, stage, view, viewport};

/// A host whose data workers answer after some ticks, and whose clock advances 16 ms per
/// tick.
struct Host {
    phantom: Phantom,
    engine: Engine,
    clock: Arc<AtomicU64>,
    /// Time that passes with every look at the clock, in milliseconds.
    step: Arc<AtomicU64>,
    /// Milliseconds that it takes to copy a brick, and for which the GPU holds up the thread after
    /// a tick.
    copying: u64,
    held_up: u64,
    /// Requests and the tick in which they are answered.
    open: Vec<(u32, Job)>,
    ticks: u32,
    delay: u32,
    report: Report,
    shows: u32,
    cancelled: usize,
}

fn gpu() -> Gpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    pollster::block_on(Gpu::open(&instance, None)).unwrap()
}

const SIZE: UVec2 = UVec2::new(200, 100);

fn two_viewports() -> Stage {
    let square = |look| viewport(look, UVec2::splat(100), 1.0);
    let volume = Viewport { id: 2, x: 100.0, ..square(Look::Volume) };
    stage(SIZE.x, SIZE.y, vec![square(Look::Z), volume])
}

fn plain(phantom: &Phantom) -> View {
    view(&phantom.info, Window::new(0.0, 60_000.0))
}

/// Samples that take their time to be copied.
struct Copying<D> {
    data: D,
    ms: u64,
    clock: Arc<AtomicU64>,
}

impl<D: BlockData> BlockData for Copying<D> {
    fn copy(&self, start: usize, out: &mut [u8]) -> bool {
        self.clock.fetch_add(self.ms, Ordering::Relaxed);
        self.data.copy(start, out)
    }
}

/// Has a program ready when it was asked for it often enough. Counts the questions.
#[derive(Clone, Debug, Default)]
struct Slow {
    asked: Arc<Mutex<BTreeMap<usize, u32>>>,
    /// Whether it also compiles what nobody needs yet.
    may_begin: bool,
}

impl Slow {
    /// Longer than anybody may have to wait for a program that is not needed yet.
    const OFTEN: u32 = 40;

    /// Programs that were begun, and those that are ready.
    fn count(&self) -> (usize, usize) {
        let asked = self.asked.lock().unwrap();
        (asked.len(), asked.values().filter(|asked| **asked > Self::OFTEN).count())
    }

    /// Programs that are on their way.
    fn compiles(&self) -> usize {
        self.asked.lock().unwrap().values().filter(|asked| **asked < Self::OFTEN).count()
    }
}

impl Compiler for Slow {
    fn compile(
        &mut self,
        number: usize,
        create: &dyn Fn() -> wgpu::RenderPipeline,
    ) -> Option<wgpu::RenderPipeline> {
        let mut asked = self.asked.lock().unwrap();
        let asked = asked.entry(number).or_default();
        *asked += 1;
        assert!(*asked <= Self::OFTEN + 1, "what is there is not asked for again");
        (*asked > Self::OFTEN).then(create)
    }

    fn is_waiting(&self) -> bool {
        false
    }

    fn may_begin(&self) -> bool {
        self.may_begin
    }

    /// The last question is that of somebody who needs the program.
    fn begin(&mut self, number: usize, _create: &dyn Fn() -> wgpu::RenderPipeline) -> bool {
        let mut asked = self.asked.lock().unwrap();
        let asked = asked.entry(number).or_default();
        *asked = Self::OFTEN.min(*asked + 1);
        *asked < Self::OFTEN
    }
}

impl Host {
    fn new(delay: u32) -> Self {
        Self::with(delay, Renderer::new(gpu()))
    }

    fn with(delay: u32, renderer: Renderer) -> Self {
        let recipe = Recipe {
            size: uvec3(150, 130, 70),
            voxel: VoxelType::U16,
            factors: vec![UVec3::splat(2), UVec3::splat(4)],
            ..Recipe::default()
        };
        let phantom = Phantom::shapes(&recipe);
        let (clock, step) = (Arc::new(AtomicU64::new(1000)), Arc::new(AtomicU64::new(0)));
        let (time, pace) = (Arc::clone(&clock), Arc::clone(&step));
        #[expect(clippy::cast_precision_loss, reason = "small numbers")]
        let now = Clock::new(move || {
            time.fetch_add(pace.load(Ordering::Relaxed), Ordering::Relaxed) as f64
        });
        let limits = Limits {
            gpu_bytes: 256 << 20,
            slices_bytes: None,
            texture_edge: 2048,
            cube_edge: 32,
            block_bytes: 1 << 20,
            loading: LoadLimits { jobs: 8, bytes: 64 << 20 },
        };
        let mut engine = Engine::new(limits, now, renderer);
        engine.set_stage(two_viewports());
        engine.open(phantom.info.clone()).unwrap();
        engine.set_view(&plain(&phantom));
        Self {
            phantom,
            engine,
            clock,
            step,
            copying: 0,
            held_up: 0,
            open: Vec::new(),
            ticks: 0,
            delay,
            report: Report::default(),
            shows: 0,
            cancelled: 0,
        }
    }

    fn tick(&mut self) -> Tick {
        self.ticks += 1;
        self.clock.fetch_add(16, Ordering::Relaxed);
        let (due, open) = self.open.drain(..).partition(|(at, _)| *at <= self.ticks);
        self.open = open;
        for (_, job) in due {
            self.answer(&job);
        }
        let mut tick = self.engine.tick();
        self.clock.fetch_add(self.held_up, Ordering::Relaxed);
        self.engine.listen();
        // Tests do not wait for the GPU by the clock.
        self.engine.renderer().gpu().device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        self.open.extend(tick.start.iter().map(|job| (self.ticks + self.delay, *job)));
        self.open.retain(|(_, job)| !tick.cancel.contains(&job.id));
        self.cancelled += tick.cancel.len();
        if let Some(report) = tick.report.take() {
            self.report = report;
        }
        self.shows += u32::from(tick.show);
        tick
    }

    /// A data worker has a block.
    fn answer(&mut self, job: &Job) {
        let (bricks, data) = self.phantom.block(&job.request);
        let stats = bricks.into_iter().map(|(_, stats)| stats).collect();
        let data = Copying { data, ms: self.copying, clock: Arc::clone(&self.clock) };
        self.engine.block_arrived(job.id, stats, Box::new(data));
    }

    /// Shows another file.
    fn go_to(&mut self, recipe: &Recipe) {
        self.phantom = Phantom::shapes(recipe);
        self.engine.open(self.phantom.info.clone()).unwrap();
        self.engine.set_view(&view(&self.phantom.info, Window::new(0.0, 255.0)));
    }

    /// Turns the volume with every tick, and says after how many more it is exact again.
    fn turn(&mut self) -> u32 {
        for _ in 0..10 {
            self.engine.gesture(2, Gesture::Orbit { dx: 3.0, dy: 1.0 });
            self.tick();
        }
        self.rest()
    }

    fn now(&self) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "small numbers")]
        let now = self.clock.load(Ordering::Relaxed) as f64;
        now
    }

    /// Ticks until the engine has nothing to do. Returns the number of ticks.
    fn rest(&mut self) -> u32 {
        let start = self.ticks;
        loop {
            let tick = self.tick();
            assert_eq!(self.engine.renderer().gpu().take_fault(), None);
            if tick.wake.is_none() && self.open.is_empty() {
                return self.ticks - start;
            }
            assert!(self.ticks - start < 2000, "never rests: {:?}", self.report);
        }
    }

    fn picture(&mut self) -> Picture {
        let mut reading = self.engine.capture().unwrap();
        self.engine.renderer().gpu().device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        reading.poll().unwrap().unwrap()
    }
}

#[test]
fn a_picture_becomes_exact_and_then_nothing_happens() {
    let mut host = Host::new(3);
    let ticks = host.rest();
    assert!(ticks < 120, "{ticks} ticks");
    assert_eq!(host.report.viewports.len(), 2);
    for viewport in &host.report.viewports {
        assert!(viewport.exact && viewport.state == State::Complete, "{viewport:?}");
        assert!(viewport.channels[0].wanted > 0);
    }
    assert_eq!(host.report.loading, 0);
    let shows = host.shows;
    for _ in 0..10 {
        assert_eq!(host.tick(), Tick::default(), "idle means idle");
    }
    assert_eq!(host.shows, shows);
    assert_eq!(host.picture().size(), SIZE);
}

/// A GPU that gives up on a program says that everything is done, and draws nothing. So it has
/// to show a pixel first.
#[test]
fn a_picture_is_called_exact_once_the_gpu_is_known_to_draw() {
    let mut host = Host::new(1);
    // Everything is drawn, and nothing else is awaited.
    let mut is_waiting = false;
    while !is_waiting {
        let is_soon = host.tick().wake == Some(host.now());
        let is_complete = host.report.viewports.iter().all(|v| v.state == State::Complete);
        is_waiting = is_soon && is_complete && !host.engine.poll();
        assert!(!is_exact(&host), "after {} ticks", host.ticks);
    }
    assert_eq!(host.tick().wake, None);
    assert!(is_exact(&host));
}

/// Compiling takes long. It begins while the first samples are on their way, but not before
/// they have been asked for.
#[test]
fn programs_are_compiled_while_data_is_loading() {
    let mut host = Host::new(1000);
    // So large that a preview of the volume is drawn first.
    let large = |look| viewport(look, UVec2::splat(800), 1.0);
    let volume = Viewport { id: 2, x: 800.0, ..large(Look::Volume) };
    host.engine.set_stage(stage(1600, 800, vec![large(Look::Z), volume]));
    let first = host.tick();
    assert!(!first.start.is_empty());
    assert!(host.engine.renderer().is_cold());
    assert_eq!(first.wake, Some(host.now()), "there is more to do");
    // First what is drawn at once: an empty slice and a preview of the volume. Then the program
    // for its exact picture.
    let ticks = (0..20).take_while(|_| host.tick().wake == Some(host.now())).count();
    assert_eq!(ticks, 2);
    assert!(!host.engine.renderer().is_cold());
    for viewport in &host.report.viewports {
        let channel = &viewport.channels[0];
        assert!(channel.wanted > 0 && channel.pending == channel.wanted, "nothing has arrived");
    }
}

/// In a browser the page would stand still if anybody waited for the compiler.
#[test]
fn nobody_waits_for_a_program() {
    let compiler = Slow::default();
    let mut host = Host::with(1, Renderer::with_compiler(gpu(), Box::new(compiler.clone())));
    let first = host.tick();
    assert!(!first.start.is_empty());
    // One for slices, one for the rays of the volume, and what makes pixels of them. It is so
    // small that it needs no preview.
    assert_eq!(compiler.count(), (3, 0));
    while compiler.count().1 == 0 {
        assert!(host.report.viewports.iter().all(|v| v.state == State::Loading && !v.exact));
        host.tick();
    }
    host.rest();
    assert!(host.report.viewports.iter().all(|v| v.state == State::Complete && v.exact));
    // On a busy GPU it may have got one after all.
    let (begun, ready) = compiler.count();
    assert_eq!(begun, ready);

    // The volume needs other programs. Until they are there it stays as it is, and the slice
    // goes on.
    let half = |picture: &Picture, right: bool| -> Vec<_> {
        let columns = if right { 100..200 } else { 0..100 };
        let rows = picture.pixels().chunks(SIZE.x as usize);
        rows.flat_map(|row| row[columns.clone()].to_vec()).collect()
    };
    let before = host.picture();
    let mut view = plain(&host.phantom);
    view.volume.mode = VolumeMode::Composite;
    view.focus.z += 10.0;
    host.engine.set_view(&view);
    host.tick();
    let (asked, there) = compiler.count();
    assert!(asked > begun && there == ready, "{asked}, {there}");
    let meanwhile = host.picture();
    assert_ne!(half(&meanwhile, false), half(&before, false));
    assert_eq!(half(&meanwhile, true), half(&before, true));
    assert!(!host.report.viewports[1].exact);
    host.rest();
    let (begun, ready) = compiler.count();
    assert_eq!(begun, ready);
    assert_ne!(half(&host.picture(), true), half(&before, true));
    // Who waits for the compiler gets the same picture.
    let mut other = Host::new(1);
    other.engine.set_view(&view);
    other.rest();
    assert_eq!(host.picture(), other.picture());
}

/// Safari compiles one program after the other. Those for the exact picture must not hold up
/// the first one.
#[test]
fn programs_for_later_wait_until_something_is_drawn() {
    let compiler = Slow::default();
    let mut host = Host::with(1, Renderer::with_compiler(gpu(), Box::new(compiler.clone())));
    // So large that a preview is drawn first.
    host.engine.set_stage(stage(800, 800, vec![viewport(Look::Volume, UVec2::splat(800), 1.0)]));
    host.tick();
    let (needed, _) = compiler.count();
    while compiler.count().1 < needed {
        assert_eq!(compiler.count().0, needed);
        host.tick();
    }
    assert!(compiler.count().0 > needed, "now the others begin");
    host.rest();
    let (begun, ready) = compiler.count();
    assert_eq!(begun, ready);
    assert!(host.report.viewports[0].exact);
}

#[test]
fn a_gesture_draws_at_once_and_settles_again() {
    let mut host = Host::new(2);
    host.rest();
    let before = host.report.clone();
    host.engine.gesture(2, Gesture::Orbit { dx: 30.0, dy: 5.0 });
    let tick = host.tick();
    assert!(tick.show, "the next refresh shows the gesture");
    assert_ne!(host.report.viewports[1].camera, before.viewports[1].camera);
    assert_eq!(host.report.viewports[0], before.viewports[0], "the slice has not moved");
    host.rest();
    assert!(host.report.viewports.iter().all(|v| v.exact));
}

/// Safari lets the thread wait after a tick until the GPU has drawn the canvas, and all that it
/// reports comes at once then.
#[test]
fn a_gpu_that_holds_up_the_thread_is_a_slow_one() {
    let turn = |held_up| {
        let mut host = Host::new(1);
        host.rest();
        host.held_up = held_up;
        host.turn()
    };
    let [quick, slow] = [0, 100].map(turn);
    assert!(slow > 2 * quick, "exact after {slow} ticks, and else after {quick}");
}

/// The thread hears nothing while it copies blocks, too, but the GPU has nothing to do then.
#[test]
fn copying_does_not_make_the_gpu_look_slow() {
    let turn = |copying| {
        let mut host = Host::new(1);
        host.copying = copying;
        host.turn()
    };
    let [quick, slow] = [0, 20].map(turn);
    assert_eq!(quick, slow);
}

/// The page is in the background: there are no ticks, but the workers go on.
#[test]
fn answers_that_wait_for_the_next_tick_are_not_asked_for_again() {
    let mut host = Host::new(1);
    host.tick();
    host.tick();
    host.delay = 1000;
    host.tick();
    let waiting = std::mem::take(&mut host.open);
    assert!(waiting.len() > 3, "{}", waiting.len());
    for (_, job) in &waiting {
        host.answer(job);
    }
    host.clock.fetch_add(3_600_000, Ordering::Relaxed);
    // Copying takes time, so that most of them wait for yet another tick.
    host.step.store(2, Ordering::Relaxed);
    let tick = host.tick();
    assert!(host.report.loading > tick.start.len(), "all copied at once: {:?}", host.report);
    assert_eq!((host.cancelled, host.report.problem), (0, None));
}

#[test]
fn lines_alone_call_for_a_new_canvas() {
    let mut host = Host::new(1);
    host.rest();
    let mut view = plain(&host.phantom);
    view.crosshair = !view.crosshair;
    host.engine.set_view(&view);
    assert!(host.tick().show);
}

/// The engine has not even had time to empty the canvas.
#[test]
fn a_file_that_follows_at_once_is_not_complete_before_it_is_drawn() {
    let compiler = Slow::default();
    let mut host = Host::with(1, Renderer::with_compiler(gpu(), Box::new(compiler.clone())));
    host.rest();
    host.engine.open(host.phantom.info.clone()).unwrap();
    // This needs another program.
    let mut view = plain(&host.phantom);
    view.volume.mode = VolumeMode::Composite;
    host.engine.set_view(&view);
    let (_, ready) = compiler.count();
    for _ in 0..3 {
        host.tick();
    }
    assert_eq!(compiler.count().1, ready, "it is not there yet");
    assert_eq!(host.report.viewports[1].state, State::Loading);
}

/// How a host recovers from a lost device or a crash.
#[test]
fn a_new_engine_with_the_same_cameras_shows_the_same_picture() {
    let mut host = Host::new(2);
    host.engine.gesture(1, Gesture::Zoom { factor: 2.0, x: 40.0, y: 40.0 });
    host.engine.gesture(2, Gesture::Orbit { dx: 40.0, dy: -20.0 });
    host.rest();
    let (picture, report) = (host.picture(), host.report.clone());
    let mut host = Host::new(1);
    for viewport in &report.viewports {
        let place = Gesture::Place { camera: viewport.camera, fitted: viewport.fitted };
        host.engine.gesture(viewport.id, place);
    }
    host.rest();
    assert_eq!(host.report, report);
    assert_eq!(host.picture(), picture);
}

#[test]
fn failures_are_counted_and_can_be_retried() {
    let mut host = Host::new(1);
    // Nothing but the coarsest level arrives.
    for _ in 0..60 {
        let tick = host.tick();
        let coarsest = 2;
        for job in tick.start.iter().filter(|job| job.request.key.level != coarsest) {
            host.open.retain(|(_, open)| open.id != job.id);
            host.engine.block_failed(job.id, Failure::Damaged);
        }
    }
    assert_eq!(host.report.problem, Some(Failure::Damaged));
    let slice = &host.report.viewports[0];
    assert_eq!(slice.state, State::Incomplete, "{slice:?}");
    assert_eq!(slice.channels[0].failed, slice.channels[0].wanted);
    host.engine.retry();
    host.rest();
    assert!(host.report.viewports.iter().all(|v| v.exact && v.state == State::Complete));
    assert_eq!(host.report.problem, None);
}

#[test]
fn another_source_cancels_what_was_loading() {
    let mut host = Host::new(50);
    host.tick();
    assert!(!host.open.is_empty());
    let count = host.open.len();
    host.engine.open(host.phantom.info.clone()).unwrap();
    let view = View { focus: DVec3::splat(20.0), ..plain(&host.phantom) };
    host.engine.set_view(&view);
    host.delay = 1;
    host.tick();
    assert_eq!(host.cancelled, count);
    host.rest();
    assert_eq!(host.report.shown.slices, IVec3::splat(20));
}

/// Somebody chooses another file. Until that is open, nothing of the previous one is left.
#[test]
fn a_closed_source_leaves_empty_viewports() {
    let mut host = Host::new(50);
    host.tick();
    let count = host.open.len();
    assert!(count > 0);
    host.engine.close();
    assert!(host.tick().show, "the canvas is emptied at once");
    assert_eq!((host.cancelled, &host.report), (count, &Report::default()));
    assert!(host.engine.capture().is_none());
    assert_eq!(host.tick(), Tick::default(), "there is nothing to do");
    host.engine.open(host.phantom.info.clone()).unwrap();
    host.engine.set_view(&plain(&host.phantom));
    host.delay = 1;
    host.rest();
    assert!(host.report.viewports.iter().all(|v| v.exact && v.state == State::Complete));
}

/// Somebody goes from one picture of a file to the next, and wants to compare them.
#[test]
fn the_picture_of_a_source_that_was_left_stays_until_the_next_one_is_there() {
    let mut host = Host::new(1);
    host.rest();
    host.engine.leave();
    assert!(!host.tick().show, "it stays on the canvas");
    let gone = Report { keeps_picture: true, ..Report::default() };
    assert_eq!(host.report, gone, "but the host hears that the source is gone");
    host.engine.open(host.phantom.info.clone()).unwrap();
    // The engine has a view of its own for every source. The host has not asked for that.
    for _ in 0..5 {
        assert!(!host.tick().show);
    }
    host.engine.set_view(&plain(&host.phantom));
    loop {
        let tick = host.tick();
        let is_there = host.report.viewports.iter().all(|v| v.state != State::Loading);
        assert_eq!((tick.show, host.report.keeps_picture), (is_there, !is_there));
        if is_there {
            break;
        }
    }
    host.rest();
    assert!(host.report.viewports.iter().all(|v| v.exact));
}

#[test]
fn the_picture_of_a_source_that_was_left_goes_after_a_quarter_of_a_second() {
    let mut host = Host::new(1);
    host.rest();
    host.delay = 1000; // Nothing of the next source arrives.
    let start = host.now();
    // Whoever goes on quickly does not see it for longer.
    for _ in 0..4 {
        host.engine.leave();
        host.engine.open(host.phantom.info.clone()).unwrap();
        host.engine.set_view(&plain(&host.phantom));
        assert!(!host.tick().show);
    }
    let shown = loop {
        let tick = host.tick();
        if tick.show {
            break host.now();
        }
        assert!(host.report.keeps_picture);
        assert!(tick.wake.is_some_and(|at| at <= start + 270.0), "nothing else may wake it");
    };
    // The host may have waited for that, because it cannot know how busy the engine is.
    assert!(!host.report.keeps_picture);
    assert!((250.0..=270.0).contains(&(shown - start)), "after {} ms", shown - start);
}

/// Another file follows. Nothing of the one before may be seen under its name.
#[test]
fn a_source_that_is_closed_after_it_was_left_leaves_empty_viewports() {
    let mut host = Host::new(1);
    host.rest();
    host.engine.leave();
    assert!(!host.tick().show);
    host.engine.close();
    assert!(host.tick().show, "the canvas is emptied at once");
    assert_eq!(host.report, Report::default());
}

/// A canvas may be larger than the GPU can draw, on a wall of screens.
#[test]
fn a_canvas_that_is_too_large_gets_fewer_pixels() {
    let mut host = Host::new(1);
    let edge = host.engine.renderer().gpu().caps().texture_edge;
    let mut stage = two_viewports();
    (stage.size, stage.pixel_ratio) = (UVec2::new(edge * 2, 100), 2.0);
    host.engine.set_stage(stage);
    assert_eq!(host.engine.stage().size, UVec2::new(edge, 50));
    assert!((host.engine.stage().pixel_ratio - 1.0).abs() < 1e-12);
}

/// Opens a series with two time points, and shows the first.
fn series(mut host: Host) -> (Host, View) {
    host.phantom = Phantom::shapes(&Recipe { times: 2, ..Recipe::default() });
    host.engine.open(host.phantom.info.clone()).unwrap();
    let view = plain(&host.phantom);
    host.engine.set_view(&view);
    host.rest();
    (host, view)
}

/// While the program for a volume is missing, the one before stays. That is the same at every
/// slice, but not at every time point.
#[test]
fn the_report_names_a_moment_when_all_of_it_has_been_drawn() {
    let renderer = Renderer::with_compiler(gpu(), Box::new(Slow::default()));
    let (mut host, mut view) = series(Host::with(1, renderer));
    // Returns the number of ticks until it is named.
    let mut go_to = |time: u32, z: f64, mode: VolumeMode| {
        (view.time, view.focus.z, view.volume.mode) = (time, z, mode);
        host.engine.set_view(&view);
        let begin = host.ticks;
        while (host.report.shown.time, host.report.shown.slices.as_dvec3()) != (time, view.focus) {
            host.tick();
        }
        let ticks = host.ticks - begin;
        host.rest();
        ticks
    };
    assert_eq!(go_to(0, 17.0, VolumeMode::Composite), 1);
    assert!(go_to(1, 17.0, VolumeMode::Mean) > Slow::OFTEN);
}

/// Nobody may take it for what was asked for.
#[test]
fn a_picture_that_is_held_is_not_called_exact() {
    let (mut host, mut view) = series(Host::new(1));
    host.delay = 1000; // Nothing of the next step arrives.
    (view.time, view.playing) = (1, Some(Playing::Time));
    host.engine.set_view(&view);
    for _ in 0..100 {
        host.tick();
        assert_eq!(host.report.shown.time, 0);
        assert!(host.report.viewports.iter().all(|v| !v.exact), "{:?}", host.report);
    }
}

/// A slow GPU needs many rounds for the exact picture. Whoever plays goes on before that.
#[test]
fn a_moment_is_named_before_its_picture_is_exact() {
    let (mut host, mut view) = series(Host::new(1));
    host.engine.set_stage(stage(800, 800, vec![viewport(Look::Volume, UVec2::splat(800), 1.0)]));
    host.rest();
    host.held_up = 60;
    let begin = host.ticks;
    for _ in 0..20 {
        view.time = 1 - view.time;
        host.engine.set_view(&view);
        while host.report.shown.time != view.time {
            host.tick();
        }
    }
    let ticks = host.ticks - begin;
    assert!(ticks < 40, "{ticks} ticks for 20 steps");
}

/// What it showed before says nothing about the canvas any more.
#[test]
fn a_viewport_that_comes_back_does_not_hold_up_the_others() {
    let renderer = Renderer::with_compiler(gpu(), Box::new(Slow::default()));
    let (mut host, mut view) = series(Host::with(1, renderer));
    let mut slice = two_viewports();
    slice.viewports.truncate(1);
    host.engine.set_stage(slice);
    view.time = 1;
    host.engine.set_view(&view);
    host.rest();
    // The program for the volume is not there yet.
    (view.focus.z, view.volume.mode) = (17.0, VolumeMode::Mean);
    host.engine.set_stage(two_viewports());
    host.engine.set_view(&view);
    let begin = host.ticks;
    while host.report.shown.slices.as_dvec3() != view.focus {
        host.tick();
    }
    let ticks = host.ticks - begin;
    assert!(ticks < Slow::OFTEN, "{ticks} ticks");
}

/// Otherwise the exact one begins when nothing has moved for a while.
#[test]
fn whoever_waits_for_the_exact_pictures_gets_them_sooner() {
    let turn = |is_waited_for| {
        let mut host = Host::new(1);
        host.rest();
        host.held_up = 20;
        host.engine.hurry(is_waited_for);
        let begin = host.now();
        host.turn();
        host.now() - begin
    };
    let [sooner, later] = [true, false].map(turn);
    assert!(sooner + 80.0 < later, "exact after {sooner} ms, and else after {later}");
}

/// A stage with a single viewport.
fn only(look: Look, edge: u32) -> Stage {
    stage(edge, edge, vec![viewport(look, UVec2::splat(edge), 1.0)])
}

/// A host that shows nothing but a volume, with a compiler that also begins what nobody needs yet.
fn volume_alone(edge: u32) -> (Host, Slow) {
    let compiler = Slow { may_begin: true, ..Slow::default() };
    let mut host = Host::with(1, Renderer::with_compiler(gpu(), Box::new(compiler.clone())));
    host.engine.set_stage(only(Look::Volume, edge));
    (host, compiler)
}

/// Ticks until something is so, and says what time it is then.
fn until(host: &mut Host, is_so: impl Fn(&Host) -> bool) -> f64 {
    let start = host.ticks;
    loop {
        host.tick();
        if is_so(host) {
            return host.now();
        }
        assert!(host.ticks - start < 2000, "never: {:?}", host.report);
    }
}

fn is_exact(host: &Host) -> bool {
    host.report.viewports.iter().all(|viewport| viewport.exact)
}

/// Somebody who looks at a volume may choose another projection next.
#[test]
fn at_rest_the_programs_of_other_projections_are_compiled() {
    let (mut host, compiler) = volume_alone(800);
    let at = until(&mut host, is_exact);
    let (needed, ready) = compiler.count();
    assert_eq!(needed, ready);
    let calm = until(&mut host, |_| compiler.count().0 > needed) - at;
    assert!((2900.0..3100.0).contains(&calm), "after {calm} ms");
    // One after the other, although each of them takes long: the GPU has drawn a pixel meanwhile.
    let mut pixels = 0;
    for _ in 0..1000 {
        pixels += u32::from(host.tick().wake == Some(host.now()));
        assert!(compiler.compiles() <= 1);
    }
    assert_eq!((pixels, compiler.compiles()), (1, 0));
    // At least one for each of the three others, and nobody has asked for them yet.
    let (begun, ready) = compiler.count();
    assert!(begun >= needed + 3 && ready == needed, "{begun}, {ready}, {needed}");
    assert_eq!(host.tick(), Tick::default(), "then there is nothing to do any more");
}

#[test]
fn a_projection_that_was_compiled_ahead_is_drawn_at_once() {
    use VolumeMode::{Composite, Maximum, Mean, Surface};
    // The large one has a preview, and a pixel of the small one several rays.
    for edge in [800, 100] {
        let (mut host, compiler) = volume_alone(edge);
        host.rest();
        let (begun, _) = compiler.count();
        let mut view = plain(&host.phantom);
        for mode in [Composite, Surface, Mean, Maximum] {
            view.volume.mode = mode;
            host.engine.set_view(&view);
            assert!(host.tick().show, "{mode:?} is there with the next refresh");
            until(&mut host, is_exact);
            assert_eq!(compiler.count().0, begun, "{mode:?} needs nothing else");
        }
    }
}

#[test]
fn whatever_happens_comes_before_programs_for_later() {
    let (mut host, compiler) = volume_alone(800);
    // Samples are on their way for eight seconds.
    host.delay = 500;
    for _ in 0..450 {
        host.tick();
    }
    let (needed, ready) = compiler.count();
    assert_eq!(needed, ready);
    host.delay = 1;
    until(&mut host, is_exact);
    until(&mut host, |_| compiler.count().0 == needed + 2);
    let asked = || compiler.asked.lock().unwrap().clone();
    let before = asked();
    host.engine.gesture(1, Gesture::Orbit { dx: 30.0, dy: 5.0 });
    assert!(host.tick().show, "the gesture waits for nobody");
    let at = until(&mut host, is_exact);
    until(&mut host, |host| host.now() > at + 2900.0);
    assert_eq!(asked(), before, "for three seconds nobody thinks of them");
    host.rest();
    assert!(compiler.count().0 > before.len(), "then it goes on");
}

/// Projections can be chosen only where a volume is all that is shown.
#[test]
fn beside_a_slice_nothing_is_compiled_ahead() {
    let (mut host, compiler) = volume_alone(800);
    let mut swapped = two_viewports();
    (swapped.viewports[0].look, swapped.viewports[1].look) = (Look::Volume, Look::Z);
    for stage in [two_viewports(), swapped, only(Look::Z, 800)] {
        host.engine.set_stage(stage);
        let ticks = host.rest();
        assert!(ticks < 180, "nobody waits for three seconds: {ticks} ticks");
        let (begun, ready) = compiler.count();
        assert_eq!(begun, ready, "somebody has needed each of them");
    }
}

/// The page would stand still for something that nobody has asked for.
#[test]
fn who_waits_for_the_compiler_compiles_nothing_ahead() {
    let mut host = Host::new(1);
    host.engine.set_stage(only(Look::Volume, 800));
    let ticks = host.rest();
    assert!(ticks < 180, "nobody waits for three seconds: {ticks} ticks");
}

/// Masks are seen from outside. The page offers no projection where nothing else is shown.
#[test]
fn for_nothing_but_masks_nothing_is_compiled_ahead() {
    let (mut host, compiler) = volume_alone(800);
    host.go_to(&Recipe { channels: 2, ..Recipe::default() });
    let mut view = view(&host.phantom.info, Window::new(99.5, 99.5));
    host.engine.set_view(&view);
    host.rest();
    let (begun, ready) = compiler.count();
    assert_eq!(begun, ready, "somebody has needed each of them");
    view.channels[1].window = Some(Window::new(0.0, 255.0));
    host.engine.set_view(&view);
    host.rest();
    let (begun, ready) = compiler.count();
    assert!(begun > ready, "beside a mask there may be other projections");
}

#[test]
fn the_next_file_gets_its_programs_too() {
    let (mut host, compiler) = volume_alone(800);
    host.rest();
    // Samples of another type need other programs.
    host.go_to(&Recipe::default());
    until(&mut host, is_exact);
    let (needed, _) = compiler.count();
    host.rest();
    assert!(compiler.count().0 > needed);
}

/// A host whose GPU was just asked for a pixel, because the first program that nobody needs is on
/// its way, and how many programs there are.
fn while_a_pixel_is_drawn() -> (Host, Slow, usize) {
    let (mut host, compiler) = volume_alone(800);
    until(&mut host, is_exact);
    let (needed, _) = compiler.count();
    assert!((0..300).any(|_| host.tick().wake == Some(host.now())));
    assert_eq!(compiler.count().0, needed + 1);
    (host, compiler, needed + 1)
}

#[test]
fn a_gesture_after_the_pixel_was_drawn_had_to_wait_for_nobody() {
    let (mut host, compiler, begun) = while_a_pixel_is_drawn();
    host.engine.gesture(1, Gesture::Orbit { dx: 3.0, dy: 1.0 });
    host.rest();
    assert!(compiler.count().0 > begun, "the others follow");
}

/// While the page is hidden there are no refreshes, and nobody sees when a program is there.
#[test]
fn a_page_that_was_hidden_for_a_minute_had_no_slow_program() {
    let (mut host, compiler, begun) = while_a_pixel_is_drawn();
    for asked in compiler.asked.lock().unwrap().values_mut() {
        *asked = (*asked).max(Slow::OFTEN - 1);
    }
    host.clock.fetch_add(60_000, Ordering::Relaxed);
    host.rest();
    assert!(compiler.count().0 > begun, "the others follow");
}
