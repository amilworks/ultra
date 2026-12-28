//! Turns a view into requests and a picture.

mod pace;
mod saving;
mod sparse;

use std::{collections::BTreeMap, mem};

use lens_core::{
    Axis, BrickKey, BrickShape, BrickStats, Failure, SourceError, SourceInfo,
    glam::UVec3,
    num,
    view::{Gesture, Ignored, Playing, Stage, View, Viewport},
};

use crate::{
    atlas::{Arrival, Atlas, BrickId, Claim},
    blocks::{Blocks, Cuts, Wishes, for_slices, room},
    cameras::{Cameras, Subject},
    frame::{AtlasSpec, Frame, Ground},
    loading::{Job, JobId, LoadLimits, Loader, Sent, Urgency},
    lost::{Lost, lost, without},
    moments::{Course, Heading, Moment, Progress, Timeline},
    on_screen::OnScreen,
    report::{Report, ViewportReport, describe},
    scene::{Scene, device_rect, resident},
    sight::{InSight, Purpose},
};
use pace::{Budget, Pace};
use saving::save;
use sparse::{Known, refine};

/// What the device allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// GPU memory for bricks, in bytes.
    pub gpu_bytes: u64,
    /// What slices beside other pictures may need of the file together, decoded, in bytes. `None`
    /// if that does not matter.
    pub slices_bytes: Option<u64>,
    /// The longest edge of a 3D texture.
    pub texture_edge: u32,
    /// The longest edge of a volume brick, a power of two.
    pub cube_edge: u32,
    /// Decoded size of one block, in bytes.
    pub block_bytes: u64,
    /// Requests in progress.
    pub loading: LoadLimits,
}

/// What to do now.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// Memory to create before anything is copied into it.
    pub atlas: Option<AtlasSpec>,
    /// Requests to start, the most urgent first.
    pub start: Vec<Job>,
    /// Requests to cancel.
    pub cancel: Vec<JobId>,
    /// The picture. Without a source it has only the empty viewports.
    pub frame: Frame,
    /// What to tell the interface.
    pub report: Report,
    /// When to plan again although nothing has happened.
    pub wake: Option<f64>,
}

/// Steps loaded ahead in the direction of the last one, and in the other direction.
const AHEAD: i32 = 6;
const BEHIND: i32 = 2;
/// Somebody who scrubs takes more than that in the time in which data arrives. For them it is as
/// many as they take in a quarter of a second, up to so many.
const FARTHEST: i32 = 32;
/// The same while nothing has moved yet, in both directions together.
const AROUND: usize = 3;
/// The same for a view that plays. With 30 steps a second these are a third of a second, and that
/// is what a distant server needs.
const PLAYED: i32 = 10;

/// What a brick is wanted for, in the order in which memory is given out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    /// Something to see in every slice,
    FirstSlice,
    /// and in the volume.
    FirstVolume,
    /// The same for the moment that is being loaded, if the view has gone on since.
    Begun,
    /// What is on screen until then. This keeps bricks, and loads none.
    Held,
    /// The rest of a slice that somebody has gone to.
    Sought,
    SlicePreview,
    Slice,
    VolumePreview,
    Volume,
    /// A volume in more detail than its size allows.
    Finer,
    /// Something to see after the next steps,
    FirstAhead,
    /// and the next steps in full.
    Ahead,
    /// The same for steps along an axis that nobody goes along.
    FirstGuess,
    Guess,
    /// Steps beyond the next one, of a volume that is finer than its size allows.
    Later,
}

impl Class {
    /// The order in which bricks are loaded: 0 comes first.
    fn turn(self) -> u8 {
        match self {
            Self::Begun => 0,
            // It follows its own first part.
            Self::FirstSlice | Self::Sought => 1,
            Self::FirstVolume => 2,
            // Coarse pictures of the next steps are small. They are worth more to somebody
            // who scrubs than the details of a slice that is gone in a moment.
            Self::FirstAhead => 3,
            Self::SlicePreview => 4,
            Self::Slice => 5,
            Self::VolumePreview => 6,
            Self::Volume => 7,
            Self::Ahead => 8,
            Self::FirstGuess => 9,
            Self::Guess => 10,
            // The next step comes first, or whoever goes on would wait for it. Those after that one
            // come last, because this may need their room.
            Self::Finer => 11,
            Self::Later => 12,
            Self::Held => 13,
        }
    }
}

/// Bricks that are wanted for the same reason: one level of one viewport.
#[derive(Debug)]
struct Want<'s, 'a> {
    class: Class,
    /// Steps away from the present slice or time point.
    steps: i32,
    purpose: Purpose,
    scene: &'s Scene<'a>,
    seen: &'s InSight,
    /// Those that have to be loaded, and for which there is room.
    missing: Vec<BrickId>,
}

impl<'s, 'a> Want<'s, 'a> {
    /// What a scene needs, level by level: first something to see.
    fn all(
        scene: &'s Scene<'a>,
        steps: i32,
        class: impl Fn(Purpose) -> Class,
    ) -> impl Iterator<Item = Self> {
        let sample = scene.choice.sample.iter().map(|seen| (Purpose::Sparse, seen));
        scene.choice.loaded().chain(sample).map(move |(purpose, seen)| {
            let class = class(purpose);
            Self { class, steps, purpose, scene, seen, missing: Vec::new() }
        })
    }

    /// Samples that the server reads from the file.
    fn reads(&self) -> u64 {
        self.scene.reads(self.seen)
    }

    /// Among those of a class, the next step comes first, and then one viewport after the other.
    fn rank(&self) -> (i32, usize, Purpose) {
        (self.steps, self.scene.turn, self.purpose)
    }

    /// `is_passing` tells whether the next step comes before the details of this one, and `is_next`
    /// whether earlier moments are on their way.
    fn urgency(&self, is_passing: bool, is_next: bool, is_playing: bool) -> Urgency {
        match self.class {
            Class::Finer => Urgency::Finer,
            Class::FirstSlice | Class::FirstVolume if is_next => Urgency::Next,
            Class::FirstSlice | Class::FirstVolume if self.scene.turn > 0 => Urgency::Beside,
            Class::Begun | Class::FirstSlice | Class::FirstVolume | Class::Sought => Urgency::First,
            Class::Ahead | Class::FirstAhead if is_playing => Urgency::Step,
            Class::Ahead | Class::FirstAhead | Class::Later | Class::Held => Urgency::Ahead,
            Class::Guess | Class::FirstGuess => Urgency::Guess,
            _ if is_passing => Urgency::Passing,
            Class::SlicePreview | Class::Slice if self.scene.turn == 0 => Urgency::Slice,
            _ => Urgency::Wanted,
        }
    }

    /// Asks for memory for each of them. Returns whether there was room for all.
    fn claim(&mut self, atlas: &mut Atlas) -> bool {
        // Those that are missing count as if they took memory, so of a sparse level only some are
        // claimed. The others follow when it is known how many of these do.
        let mut missing = self.seen.sparse.unwrap_or(u64::MAX);
        for id in self.scene.every_id(self.seen) {
            if (self.class == Class::Held || missing == 0) && atlas.get(&id).is_none() {
                continue;
            }
            match atlas.claim(id) {
                Claim::Missing { first: true } => {
                    self.missing.push(id);
                    missing -= 1;
                }
                Claim::Missing { first: false } | Claim::There => {}
                Claim::NoRoom => return false,
            }
        }
        true
    }
}

/// A source with the view of it.
#[derive(Debug)]
struct Open {
    info: SourceInfo,
    cuts: Cuts,
    /// As it is drawn.
    view: View,
    ignored: Vec<Ignored>,
}

/// The planner. See the [crate] documentation.
#[derive(Debug)]
pub struct Planner {
    limits: Limits,
    open: Option<Open>,
    stage: Stage,
    cameras: Cameras,
    timeline: Timeline,
    /// The channels that cannot be loaded, as far as is known.
    lost: Vec<Lost>,
    on_screen: Vec<OnScreen>,
    /// The level that every volume shows, by the number of the viewport.
    shown: Vec<(u32, u32)>,
    pace: Pace,
    atlas: Option<Atlas>,
    loader: Loader,
}

impl Planner {
    /// A planner with nothing to show.
    #[must_use]
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            open: None,
            stage: Stage::default(),
            cameras: Cameras::default(),
            timeline: Timeline::default(),
            lost: Vec::new(),
            on_screen: Vec::new(),
            shown: Vec::new(),
            pace: Pace::default(),
            atlas: None,
            loader: Loader::new(limits.loading),
        }
    }

    /// Forgets the source, its view and its cameras. Only the empty viewports are left.
    /// Returns the requests to cancel.
    pub fn close(&mut self) -> Vec<JobId> {
        self.open = None;
        self.cameras = Cameras::default();
        self.timeline = Timeline::default();
        self.lost = Vec::new();
        self.on_screen = Vec::new();
        self.shown = Vec::new();
        self.pace = Pace::default();
        self.atlas = None;
        self.loader.clear()
    }

    /// Shows another source with its first view and forgets everything about the previous
    /// one. Returns the requests to cancel.
    ///
    /// # Errors
    /// When the description contradicts itself. The planner then has nothing to show.
    pub fn open(&mut self, info: SourceInfo) -> Result<Vec<JobId>, SourceError> {
        let cancelled = self.close();
        info.validate()?;
        let (view, ignored) = View::first(&info).for_source(&info);
        let cuts = Cuts::new(&info, &self.limits);
        self.loader.limit(self.limits.loading.suiting(&info));
        self.open = Some(Open { info, cuts, view, ignored });
        Ok(cancelled)
    }

    /// The source.
    #[must_use]
    pub fn source(&self) -> Option<&SourceInfo> {
        self.open.as_ref().map(|open| &open.info)
    }

    /// The view as it is drawn.
    #[must_use]
    pub fn view(&self) -> Option<&View> {
        self.open.as_ref().map(|open| &open.view)
    }

    /// Changes what is shown. Without a source this has no effect.
    pub fn set_view(&mut self, view: &View) {
        if let Some(open) = &mut self.open {
            (open.view, open.ignored) = view.for_source(&open.info);
        }
    }

    /// Changes where it is drawn. Viewports with a new number, or that look at something
    /// else, get a new camera.
    pub fn set_stage(&mut self, stage: Stage) {
        self.stage = stage;
    }

    /// Where it is drawn.
    #[must_use]
    pub fn stage(&self) -> &Stage {
        &self.stage
    }

    /// Moves the camera of a viewport.
    pub fn gesture(&mut self, viewport: u32, gesture: Gesture) {
        if let Some(Open { info, view, .. }) = &self.open {
            let subject = Subject { info, view, stage: &self.stage };
            self.cameras.gesture(subject, viewport, gesture);
        }
    }

    /// Tries everything again that failed.
    pub fn retry(&mut self) {
        self.loader.retry();
    }

    /// What the server has sent for a request: chunks with so many samples, and nothing for those
    /// that were in a cache. The quickest of its answers began after this time. Both together
    /// tell how much has to be on its way for a line that is never idle.
    ///
    /// To be told before the block has [`arrived`](Self::arrived). Without it, every block counts
    /// as sent, by a server next door.
    pub fn sent(&mut self, job: JobId, samples: u64, after_ms: Option<f64>) {
        let size = self.open.as_ref().map_or(1, |open| open.info.voxel.size() as u64);
        self.loader.sent(job, Sent { bytes: samples.saturating_mul(size), after_ms });
    }

    /// Whoever makes the blocks is at work, although none has arrived for long. A decoder may have to go
    /// through thousands of pictures for one.
    pub const fn alive(&mut self, now: f64) {
        self.loader.alive(now);
    }

    /// A block is about to be copied. Returns, for each of its bricks, where to, or `None` for
    /// a brick that needs no memory. [`plan`](Self::plan) again before drawing.
    pub fn arrived(
        &mut self,
        job: &Job,
        bricks: &[(BrickKey, BrickStats)],
        now: f64,
    ) -> Vec<Option<UVec3>> {
        self.loader.finished(job.id, now);
        let mut place = |(key, stats): &(BrickKey, BrickStats)| match self
            .atlas
            .as_mut()?
            .arrive((job.request.brick, *key), *stats)
        {
            Arrival::Upload(origin) => Some(origin),
            Arrival::Noted | Arrival::NoRoom => None,
        };
        bricks.iter().map(&mut place).collect()
    }

    /// A request has failed.
    pub fn failed(&mut self, id: JobId, failure: Failure, now: f64) {
        self.loader.failed(id, failure, now);
    }

    /// The stage before there is anything on it.
    fn empty_frame(&self) -> Frame {
        let Stage { size, pixel_ratio, background, viewports, .. } = &self.stage;
        let ground = |viewport: &Viewport| Ground {
            rect: device_rect(viewport, *pixel_ratio, *size),
            color: viewport.background,
        };
        Frame {
            size: *size,
            background: *background,
            grounds: viewports.iter().take(Stage::MAX_VIEWPORTS).map(ground).collect(),
            passes: Vec::new(),
            lines: Vec::new(),
        }
    }

    /// Decides what to load and what to draw.
    pub fn plan(&mut self, now: f64) -> Plan {
        let mut frame = self.empty_frame();
        let Some(Open { info, cuts, view, ignored }) = &self.open else {
            return Plan { frame, ..Plan::default() };
        };
        let mut plan = Plan::default();
        let subject = Subject { info, view, stage: &self.stage };
        let blocks = Blocks { info, limits: &self.limits };
        self.cameras.meet(subject);
        let atlas = self.atlas.get_or_insert_with(|| {
            let spec = cuts.atlas(info, &self.limits);
            plan.atlas = Some(spec);
            Atlas::new(spec)
        });

        let asked = Moment::of(info, view);
        self.timeline.play(view.playing);
        if self.timeline.ask(asked, now) {
            self.pace.went_on(self.timeline.is_late());
        }
        let scrubs_until = self.timeline.scrubs_until();
        let heading = self.timeline.heading(now);
        let next = next_time(info, asked, heading).filter(|_| view.playing.is_none());
        let known = Known { atlas, loader: &self.loader, blocks, shown: &self.shown, next };
        let beat = |axis| self.timeline.beat(axis, now);
        let mut scenes = look(subject, cuts, &self.cameras, &known, asked, beat);
        let budget = Budget { subject, asked, atlas, loader: &self.loader };
        let finer = self.pace.keep_up(&mut scenes, &budget);
        take_turns(&mut scenes);
        let volumes = scenes.iter().filter(|scene| scene.normal().is_none());
        self.shown =
            volumes.filter_map(|scene| Some((scene.viewport.id, scene.level()?))).collect();

        let is_there = |id: &BrickId| resident(subject, atlas, id).is_some();
        // A brick that will never arrive is not worth waiting for.
        let is_over = |id: &BrickId| is_there(id) || blocks.is_lost(&self.loader, *id);
        let known = view.channels.iter().filter(|channel| channel.window.is_some());
        let known: Vec<u32> = known.map(|channel| channel.channel).collect();
        self.lost = lost(&known, &self.lost, &scenes, is_there, (&self.loader, blocks));
        let expected: Vec<Vec<u32>> =
            scenes.iter().map(|scene| without(&known, &self.lost, scene)).collect();
        let before = mem::take(&mut self.on_screen);
        // What a moment brings, with the channels to expect. A picture that is on screen already,
        // such as a volume while somebody goes through slices, has the same holes at every moment.
        let to_come = |moment: Moment| {
            let all = scenes.iter().map(move |scene| scene.at(moment, is_there)).zip(&expected);
            all.filter(|(scene, _)| !before.iter().any(|picture| picture.shows(scene)))
        };
        let showing = self.timeline.show(
            now,
            |moment| {
                to_come(moment).all(|(scene, channels)| {
                    channels.iter().all(|channel| scene.covers(*channel, is_over))
                })
            },
            |moment| {
                to_come(moment).all(|(scene, channels)| {
                    channels.iter().all(|channel| scene.is_sharp(*channel, is_over))
                })
            },
        );
        let held: Vec<_> = if showing.moment == asked {
            Vec::new()
        } else {
            scenes.iter().map(|scene| scene.at(showing.moment, is_there)).collect()
        };
        // Nothing arrives after a refusal either, but that is no reason to uncover holes.
        let is_settled =
            |id: &BrickId| is_there(id) || self.loader.is_broken(&blocks.block_of(*id));
        let pictures = if held.is_empty() { &scenes } else { &held };
        for (scene, expected) in pictures.iter().zip(&expected) {
            scene.lines(showing.moment, &mut frame.lines);
            // What is lost at the newest moment may be there at the one that is held.
            let channels = if held.is_empty() { expected } else { &known };
            let picture = OnScreen::new(scene, channels, &before, is_there, is_settled);
            frame.passes.push(scene.pass(atlas, &picture.channels));
            self.on_screen.push(picture);
        }
        plan.frame = frame;

        // How many of the first bricks of these channels are there or on their way.
        let progress = |moment| {
            let requested =
                |id: &BrickId| is_there(id) || self.loader.is_loading(&blocks.block_of(*id));
            let (mut some, mut all) = (false, true);
            for (scene, channels) in to_come(moment) {
                for id in scene.first_ids().filter(|(_, key)| channels.contains(&key.channel)) {
                    let requested = requested(&id);
                    some |= requested;
                    all &= requested;
                }
            }
            match (some, all) {
                (_, true) => Progress::All,
                (true, false) => Progress::Some,
                (false, false) => Progress::Nothing,
            }
        };
        let target = self.timeline.pursue(now, progress);
        let begun: Vec<_> = if target == asked {
            Vec::new()
        } else {
            scenes.iter().map(|scene| scene.at(target, is_there)).collect()
        };
        let mut next = ahead(&scenes, asked, heading, view.playing, is_there);
        next.extend((PLAYED..).zip(finer).map(|(cost, scene)| Step {
            scene,
            cost,
            is_guess: true,
        }));
        // Until somebody has moved, all that matters is the picture that was asked for. Then coarse
        // levels in thick chunks pay off for whoever goes through what is in them, and beside a
        // volume, which needs them anyway. One slice in time gains nothing from them, so they wait
        // for the details of the next steps, too.
        let is_only_time = view.playing == Some(Playing::Time)
            && scenes.len() == 1
            && now >= scrubs_until
            && info.levels.last().is_some_and(|coarsest| coarsest.chunk.t <= 1);
        let stand_in = if is_only_time {
            Some(Class::Ahead)
        } else if heading == Heading::default() {
            Some(Class::SlicePreview)
        } else {
            None
        };
        // Others wait for no more than a portion of it.
        let (sought, portion) = (self.timeline.sought(now), self.loader.portion());
        let bytes = info.voxel.size() as u64;
        let is_sought = |scene: &Scene<'_>| {
            let is_new = scene.normal().is_some_and(|axis| sought[axis.index()]);
            is_new && scene.cost().saturating_mul(bytes) <= portion
        };
        let mut wants = wants(&scenes, &next, stand_in, is_sought);
        wants.extend(begun.iter().filter_map(|scene| Want::all(scene, 0, |_| Class::Begun).next()));
        wants.extend(held.iter().flat_map(|scene| Want::all(scene, 0, |_| Class::Held)));
        wants.sort_by_key(|want| (want.class, want.rank()));
        let coming = self.timeline.coming();
        let to_finish: Vec<_> = coming.iter().flat_map(|moment| to_come(*moment)).collect();
        atlas.begin();
        // Sizes of bricks for which there is no room left. What comes later gets none either.
        let mut full = Vec::new();
        for want in &mut wants {
            let size = want.scene.brick.stored_size();
            if !full.contains(&size) && !want.claim(atlas) {
                full.push(size);
            }
        }
        wants.sort_by_key(|want| (want.class.turn(), want.rank()));
        let mut wishes = Wishes::new(blocks);
        for (scene, _) in &to_finish {
            for id in scene.first_ids().filter(|id| atlas.get(id).is_none()) {
                wishes.add(id, Urgency::First);
            }
        }
        // Portions of an earlier moment that have not been requested yet come first, too.
        let is_next = !coming.is_empty() || target != asked;
        let given_up = |id: &BrickId| blocks.is_lost(&self.loader, *id);
        let most = most_read(&wants, scenes.len(), given_up);
        let is_computing = most < u64::MAX;
        // A view that is late does not wait for the details of this step. So in each viewport the
        // line is for the next one, until that has everything.
        let is_awaited = |want: &&Want<'_, '_>| {
            self.timeline.is_late() && want.steps == 1 && !want.missing.iter().all(given_up)
        };
        let part = |want: &Want<'_, '_>| (want.scene.viewport.id, want.class);
        let awaited: Vec<_> = wants.iter().filter(is_awaited).map(part).collect();
        for want in &wants {
            let lacks = |class| awaited.contains(&(want.scene.viewport.id, class));
            let is_detail = matches!(want.purpose, Purpose::Preview | Purpose::Wanted);
            // The coarse picture of the next step comes before all details that cost more. Even a
            // few of them would hold up every step, and come too late for their own.
            let is_dear = is_detail && !want.scene.is_cheaper_than_coarse();
            if is_dear && lacks(Class::FirstAhead) {
                continue;
            }
            let is_late = is_detail && want.reads() > most;
            let is_passing = now < scrubs_until || lacks(Class::FirstAhead) || lacks(Class::Ahead);
            let urgency = want.urgency(is_passing, is_next, view.playing.is_some());
            // More detail than the size allows gives way to everything that somebody waits for, and
            // what comes after that does, too.
            let mut others = wishes.list.iter();
            if urgency == Urgency::Finer && others.any(|wish| self.loader.is_awaited(wish)) {
                break;
            }
            let urgency = match urgency {
                _ if is_late => Urgency::Guess,
                // The line is idle until the server has computed the first parts.
                Urgency::Wanted if is_computing && want.scene.normal().is_some() => Urgency::Slice,
                urgency => urgency,
            };
            want.missing.iter().for_each(|id| wishes.add(*id, urgency));
        }
        let changes = self.loader.update(&wishes.list, now);

        let is_drawn =
            |channel: &u32| self.on_screen.iter().any(|picture| picture.channels.contains(channel));
        plan.start = changes.start;
        plan.cancel = changes.cancel;
        let is_loading = !wishes.list.is_empty();
        let rest = (now < scrubs_until && is_loading).then_some(scrubs_until);
        let stays = self.timeline.stays_from().filter(|from| now < *from && is_loading);
        let stops = self.timeline.stops_at(now).filter(|_| is_loading);
        let wakes = [showing.wake, changes.wake, rest, stays, stops];
        plan.wake = wakes.into_iter().flatten().reduce(f64::min);
        plan.report = Report {
            viewports: scenes
                .iter()
                .filter_map(|scene| {
                    let eye = self.cameras.eye(scene.viewport.look)?;
                    let report = describe(scene, eye, atlas, &self.loader, blocks);
                    // One that is held is not the picture that was asked for.
                    let exact = self.on_screen.iter().any(|picture| picture.shows(scene));
                    Some(ViewportReport { exact, ..report })
                })
                .collect(),
            shown: showing.moment,
            channels: known.into_iter().filter(is_drawn).collect(),
            ignored: ignored.clone(),
            loading: self.loader.active(),
            problem: self.loader.problem(&wishes.list),
            keeps_picture: false,
        };
        plan
    }
}

/// Looks through every viewport.
///
/// They share the memory. If there is enough for what all of them need, and for one more
/// slice, everybody gets that. Otherwise slices get up to half of it, but rarely need that
/// much. A volume uses everything they leave, apart from some room for the next slices.
///
/// That counts all bricks alike. Three more rules look at what they cost: slices may come from
/// another level to be there [in time](Scene::in_time), those beside other pictures may be coarser
/// because they are [saving], and a volume may be finer because it is [sparse].
fn look<'a>(
    subject: Subject<'a>,
    cuts: &Cuts,
    cameras: &Cameras,
    known: &Known<'_>,
    moment: Moment,
    beat: impl Fn(Axis) -> Option<f64>,
) -> Vec<Scene<'a>> {
    let channels = subject.view.channels.len().max(1) as u64;
    let pages = u64::from(known.atlas.spec().page_count());
    let samples = |bytes: u64| bytes / subject.info.voxel.size() as u64;
    let slices_bytes = known.blocks.limits.slices_bytes;
    let is_alone = subject.stage.viewports.len() < 2;
    let to_load = slices_bytes.filter(|_| !is_alone).map(samples);
    // Whether somebody goes on before all of a slice is here. Beside others, it has half the line.
    let is_late = |scene: &Scene<'_>| {
        let bytes = scene.cost().saturating_mul(subject.info.voxel.size() as u64);
        let takes_ms = known.loader.takes_ms(bytes) * if is_alone { 1.0 } else { 2.0 };
        scene.normal().and_then(&beat).is_some_and(|beat| takes_ms > beat)
    };
    let look_through =
        |viewports: &[(usize, &'a Viewport)], share: u64, cut: bool| -> Vec<(usize, Scene<'a>)> {
            let count = viewports.len() as u64;
            let mut scenes: Vec<_> = viewports
                .iter()
                .filter_map(|&(place, viewport)| {
                    let camera = cameras.eye(viewport.look)?.camera;
                    let scene = |brick| {
                        let room = room(share, count, brick) / channels;
                        Scene::new(subject, viewport, camera, moment, (brick, room))
                    };
                    // If the volume has brought all of the level that suits the pixels, every slice
                    // of it is there at once.
                    let brought = cuts.of_volume(viewport.look).filter(|_| cut).and_then(scene);
                    let brought = brought.filter(|scene| !scene.choice.is_limited());
                    let brought = brought.filter(|scene| scene.has_whole_level(known.atlas));
                    let mut scene = brought.or_else(|| scene(cuts.brick(viewport.look)))?;
                    scene.is_late = is_late(&scene);
                    Some((place, scene))
                })
                .collect();
            if let Some(limit) = to_load {
                save(&mut scenes, limit, |_| true);
            }
            scenes
        };

    // What these slices leave, with some of the next ones.
    let left = |slices: Vec<&(usize, Scene<'a>)>| {
        let taken = |steps| {
            let bricks = |_: &Scene<'_>, seen: &InSight| seen.bricks.len() as u64 * steps;
            pages_for(slices.iter().map(|(_, scene)| scene), channels, bricks)
        };
        let with_next = taken(u64::from(num::to_u32(1 + AHEAD + BEHIND)));
        pages.saturating_sub(with_next.min(pages / 4).max(taken(1)))
    };

    let viewports: Vec<_> =
        subject.stage.viewports.iter().take(Stage::MAX_VIEWPORTS).enumerate().collect();
    let (volumes, slices): (Vec<_>, Vec<_>) =
        viewports.iter().partition(|(_, viewport)| viewport.look.normal().is_none());
    let mut scenes = look_through(&viewports, pages * viewports.len() as u64, true);
    let two_slices = |scene: &Scene<'_>, seen: &InSight| {
        seen.bricks.len() as u64 * if scene.normal().is_some() { 2 } else { 1 }
    };
    if pages_for(scenes.iter().map(|(_, scene)| scene), channels, two_slices) > pages {
        let share = if volumes.is_empty() { pages } else { for_slices(pages) };
        // Slices that are cut from what the volume has brought count as if they were not. If it had
        // to leave room for bricks of its own, it would get coarser, and then finer again, because
        // nothing could be cut from it any more.
        let left = left(look_through(&slices, share, false).iter().collect());
        scenes = look_through(&slices, share, true);
        scenes.extend(look_through(&volumes, left, false));
    }
    // While time plays, each step is gone before that much of it could arrive.
    if subject.view.playing != Some(Playing::Time) {
        // Those that are cut from what the volume has brought take nothing more.
        let is_apart = |(_, scene): &&(usize, Scene<'_>)| {
            let look = scene.viewport.look;
            look.normal().is_some() && scene.brick == cuts.brick(look)
        };
        let left = left(scenes.iter().filter(is_apart).collect());
        for (_, scene) in scenes.iter_mut().filter(|(_, scene)| scene.normal().is_none()) {
            refine(scene, known, room(left, volumes.len() as u64, scene.brick));
        }
    }
    // Not before, because what there is room for must not depend on what has arrived, or on how
    // fast somebody goes on. Otherwise a volume would get finer once a slice is shown from its
    // boxes, which take less memory than level 0, push these out, give way again, and so on.
    let there = |id: &BrickId| resident(subject, known.atlas, id).is_some();
    let mut scenes: Vec<_> =
        scenes.into_iter().map(|(place, scene)| (place, scene.in_time(there))).collect();
    // Boxes hold the next slices, too. If that is more than a phone may load, the slice that
    // somebody goes through is shown coarser. Those beside it stay as they are.
    if let Some(limit) = to_load {
        save(&mut scenes, limit, |scene| scene.is_late);
    }
    scenes.sort_unstable_by_key(|(place, _)| *place);
    scenes.into_iter().map(|(_, scene)| scene).collect()
}

/// Gives each viewport its turn. An axial slice may need one chunk of the file and the others all
/// of them. Slices come before volumes, also if one of these needs less because it is shown coarser.
fn take_turns(scenes: &mut [Scene<'_>]) {
    let needs = scenes.iter().map(|scene| (scene.normal().is_none(), scene.cost()));
    let mut order: Vec<_> = needs.zip(0..).collect();
    order.sort_unstable();
    for (turn, (_, place)) in order.into_iter().enumerate() {
        if let Some(scene) = scenes.get_mut::<usize>(place) {
            scene.turn = turn;
        }
    }
}

/// Pages for what viewports need, with so many `bricks` of each channel at a level.
fn pages_for<'s, 'a: 's>(
    scenes: impl Iterator<Item = &'s Scene<'a>>,
    channels: u64,
    bricks_of: impl Fn(&Scene<'a>, &InSight) -> u64,
) -> u64 {
    // Viewports that look at the same cubes share them, and no level has more than all of its
    // bricks.
    let mut bricks: BTreeMap<(BrickShape, u32), u64> = BTreeMap::new();
    for scene in scenes {
        for (_, seen) in scene.choice.loaded() {
            let all = num::volume(scene.brick.grid(scene.geometry(seen.level).size));
            let count = bricks.entry((scene.brick, seen.level)).or_default();
            *count += bricks_of(scene, seen);
            *count = (*count).min(all * u64::from(scene.subject.info.times));
        }
    }
    // Bricks with the same size share pages.
    let mut sizes: BTreeMap<[u32; 3], u64> = BTreeMap::new();
    for ((brick, _), count) in bricks {
        *sizes.entry(brick.stored_size().to_array()).or_default() += count * channels;
    }
    let slots = |size: [u32; 3]| num::volume(AtlasSpec::PAGE / UVec3::from(size));
    sizes.into_iter().map(|(size, count)| count.div_ceil(slots(size))).sum()
}

/// What the view and the next steps need, in no particular order. With a `stand_in`, the details of
/// a slice come first if they cost less than a coarse picture, and that one is of this class.
fn wants<'s, 'a>(
    scenes: &'s [Scene<'a>],
    next: &'s [Step<'a>],
    stand_in: Option<Class>,
    is_sought: impl Fn(&Scene<'a>) -> bool,
) -> Vec<Want<'s, 'a>> {
    let stand_in = move |scene: &Scene<'_>| {
        stand_in.filter(|_| scene.normal().is_some() && scene.is_cheaper_than_coarse())
    };
    let now = scenes.iter().flat_map(move |scene| {
        let is_slice = scene.normal().is_some();
        let is_sought = is_sought(scene);
        let stand_in = stand_in(scene);
        Want::all(scene, 0, move |purpose| match (purpose, is_slice) {
            (Purpose::First, true) => stand_in.unwrap_or(Class::FirstSlice),
            (Purpose::Wanted, true) if stand_in.is_some() => Class::FirstSlice,
            (Purpose::First, false) => Class::FirstVolume,
            // Whoever waits for the rest does not wait for a level in between that costs more.
            (Purpose::Preview, true) if is_sought && !scene.has_cheap_preview() => {
                Class::SlicePreview
            }
            (Purpose::Preview | Purpose::Wanted, true) if is_sought => Class::Sought,
            (Purpose::Preview, true) => Class::SlicePreview,
            (Purpose::Preview, false) => Class::VolumePreview,
            // It takes the turn of the level in between if that is left out.
            (Purpose::Wanted, true) if scene.choice.is_straight => Class::SlicePreview,
            (Purpose::Wanted | Purpose::Sparse, true) => Class::Slice,
            (Purpose::Wanted, false) => Class::Volume,
            (Purpose::Sparse, false) => Class::Finer,
        })
    });
    let next = next.iter().flat_map(move |&Step { ref scene, cost, is_guess }| {
        let is_sharp_first = stand_in(scene).is_some();
        let is_later = cost > 1 && scene.choice.is_refined();
        let all = Want::all(scene, cost, move |purpose| match (purpose, is_guess) {
            (Purpose::First, false) if is_sharp_first => Class::Ahead,
            (Purpose::Wanted, false) if is_sharp_first => Class::FirstAhead,
            (Purpose::First, false) => Class::FirstAhead,
            (Purpose::First, true) => Class::FirstGuess,
            _ if is_later => Class::Later,
            (_, false) => Class::Ahead,
            (_, true) => Class::Guess,
        });
        // Nobody knows yet what a level is like at another moment that is sparse at this one.
        all.filter(|want| want.purpose != Purpose::Sparse)
    });
    now.chain(next).collect()
}

/// The next time point of somebody who goes through time.
fn next_time(info: &SourceInfo, now: Moment, heading: Heading) -> Option<Moment> {
    let Course { direction, .. } = heading.time;
    let time = now.time.checked_add_signed(direction).filter(|time| *time < info.times)?;
    (direction != 0).then_some(Moment { time, ..now })
}

/// The most that may be read from the file for details, in samples. There is no limit, unless the
/// server has yet to compute first parts from it.
///
/// Both share the disk. Details that need it for a time D, beside first parts that need it for F,
/// are there after 2 D instead of F + D. But the first parts of all `viewports` come later by D. So
/// it pays if D is less than F / (`viewports` + 1).
fn most_read(wants: &[Want<'_, '_>], viewports: usize, given_up: impl Fn(&BrickId) -> bool) -> u64 {
    let is_coming = |want: &&Want<'_, '_>| {
        let is_first = want.purpose == Purpose::First && want.steps == 0;
        is_first && want.scene.is_computed(want.seen) && !want.missing.iter().all(&given_up)
    };
    let reads = wants.iter().filter(is_coming).map(Want::reads).max();
    reads.map_or(u64::MAX, |reads| reads / (viewports as u64 + 1))
}

/// A viewport as it would look after one of the next steps.
struct Step<'a> {
    scene: Scene<'a>,
    /// How unlikely it is.
    cost: i32,
    /// Whether nothing shows that somebody will go there.
    is_guess: bool,
}

/// The viewports that the next steps would change. Who goes along one axis has not moved along the
/// others, and a view that plays does not go there.
fn ahead<'a>(
    scenes: &[Scene<'a>],
    now: Moment,
    heading: Heading,
    playing: Option<Playing>,
    is_there: impl Fn(&BrickId) -> bool,
) -> Vec<Step<'a>> {
    let places = |axis: Option<Axis>, course: Course, at: i32, count: u32| -> Vec<(i32, i32)> {
        let Course { direction, pace, .. } = course;
        let count = num::to_i32(count);
        if let Some(playing) = playing {
            // The last one is followed by the first.
            let steps = if playing.normal() == axis { PLAYED.min(count - 1) } else { 0 };
            return (1..=steps).map(|step| (step, (at + step) % count)).collect();
        }
        let exists = |(_, place): &(i32, i32)| (0..count).contains(place);
        if direction == 0 {
            let both = (1..=AHEAD).flat_map(|step| [(step, at + step), (step, at - step)]);
            return both.filter(exists).take(AROUND).collect();
        }
        let steps = num::floor_i32(pace).clamp(AHEAD, FARTHEST);
        let on = (1..=steps).map(|step| (step, at + step * direction));
        let back = (1..=BEHIND).map(|step| (step * 3, at - step * direction));
        on.chain(back).filter(exists).collect()
    };
    let is_guess = |course: Course| playing.is_none() && course.direction == 0;
    let mut next = Vec::new();
    for scene in scenes {
        let info = scene.subject.info;
        if let Some(normal) = scene.normal() {
            let i = normal.index();
            let (course, count) = (heading.slices[i], info.size()[i]);
            for (cost, slice) in places(Some(normal), course, now.slices[i], count) {
                let mut slices = now.slices;
                slices[i] = slice;
                let scene = scene.at(Moment { slices, ..now }, &is_there);
                next.push(Step { scene, cost, is_guess: is_guess(course) });
            }
        }
        // A volume is large. It is loaded ahead only for somebody who moves through time.
        if scene.normal().is_some() || !is_guess(heading.time) {
            for (cost, time) in places(None, heading.time, num::to_i32(now.time), info.times) {
                let scene = scene.at(Moment { time: num::to_u32(time), ..now }, &is_there);
                next.push(Step { scene, cost, is_guess: is_guess(heading.time) });
            }
        }
    }
    next
}

#[cfg(test)]
mod tests;
