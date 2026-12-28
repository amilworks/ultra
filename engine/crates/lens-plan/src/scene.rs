//! One viewport at one moment, and the [`Pass`] that draws it.

use std::rc::Rc;

use lens_core::{
    Axis, BrickKey, BrickShape, BrickStats, CodeWindow, Level, LevelGeometry, Semantics, Tone,
    VoxelType,
    camera::Extent,
    color::label_of,
    glam::{DMat3, UVec2, UVec3, Vec2},
    num::{self, narrow},
    view::{Camera, ChannelView, Interpolation, Playing, Viewport, VolumeMode},
};

use crate::{
    atlas::{Atlas, BrickId, Place, Resident},
    cameras::Subject,
    frame::{
        Channel, Filter, Line, PageEntry, PageWindow, Pass, PassKind, PlaneGrid, PlaneLevel,
        PlanePass, Rays, Rect, VolumeLevel, VolumePass,
    },
    moments::Moment,
    on_screen::Picture,
    overlay::Pen,
    report::Saving,
    sight::{BrickBox, Choice, InSight, PlaneSight, Purpose, Sight, VolumeSight},
};

/// A brick that is in memory and can be shown. The colours of a picture are right only together,
/// and one of them may be gone, because memory is given up brick by brick.
pub(crate) fn resident<'a>(
    subject: Subject<'_>,
    atlas: &'a Atlas,
    id: &BrickId,
) -> Option<&'a Resident> {
    let (shape, key) = *id;
    let is_loaded = |channel| atlas.get(&(shape, BrickKey { channel, ..key })).is_some();
    let colors = &subject.view.channels;
    let is_right = subject.info.semantics != Semantics::Rgb
        || colors.iter().all(|color| is_loaded(color.channel));
    atlas.get(id).filter(|_| is_right)
}

/// A viewport at one moment, with everything decided except which bricks are in memory.
#[derive(Clone, Debug)]
pub(crate) struct Scene<'a> {
    pub(crate) subject: Subject<'a>,
    pub(crate) viewport: &'a Viewport,
    pub(crate) rect: Rect,
    pub(crate) brick: BrickShape,
    pub(crate) time: u32,
    pub(crate) sight: Rc<Sight<'a>>,
    pub(crate) choice: Rc<Choice>,
    /// Bricks per channel that it may use.
    room: u64,
    /// How many of the levels that would suit its pixels better it leaves out. `None` if it may
    /// show level 0 instead of the best one.
    coarser: Option<usize>,
    /// Whether somebody who goes through slices is at the next one before level 0 is here.
    pub(crate) is_late: bool,
    pub(crate) saving: Option<Saving>,
    /// Whether it is coarser than it would be if it did not play.
    pub(crate) keeps_pace: bool,
    /// Its position among the viewports. Slices come first, and of these the one with the least to
    /// load.
    pub(crate) turn: usize,
}

impl<'a> Scene<'a> {
    /// Looks through a camera. `None` if the viewport has no pixels.
    pub(crate) fn new(
        subject: Subject<'a>,
        viewport: &'a Viewport,
        camera: Camera,
        moment: Moment,
        (brick, room): (BrickShape, u64),
    ) -> Option<Self> {
        let Subject { info, view, stage } = subject;
        let rect = device_rect(viewport, stage.pixel_ratio, stage.size);
        if rect.size.min_element() == 0 {
            return None;
        }
        let extent = Extent {
            logical: rect.size.as_dvec2() / stage.pixel_ratio,
            pixel_ratio: stage.pixel_ratio,
        };
        let compares = |channel: &ChannelView| {
            let scale = info.channels.get(channel.channel as usize)?.scale;
            Some(channel.tone(scale)?.window.is_threshold())
        };
        let sight = match camera {
            Camera::Plane(camera) => {
                let slice = moment.slices[camera.normal.index()];
                let layout = info.space.layout(camera.normal, view.convention);
                let frame = camera.frame(&info.space, extent, f64::from(slice), layout);
                let compares = view.channels.iter().any(|channel| compares(channel) == Some(true));
                let slab = view.slab;
                Sight::Plane(PlaneSight { info, layout, frame, extent, slice, slab, compares })
            }
            Camera::Volume(camera) => {
                Sight::Volume(VolumeSight::new(info, camera, extent, &view.volume))
            }
        };
        let choice = Rc::new(sight.choose(brick, room, None));
        Some(Self {
            subject,
            viewport,
            rect,
            brick,
            time: moment.time,
            sight: Rc::new(sight),
            choice,
            room,
            coarser: None,
            is_late: false,
            saving: None,
            keeps_pace: false,
            turn: 0,
        })
    }

    pub(crate) fn picture(&self) -> Picture {
        let slice = match &*self.sight {
            Sight::Plane(plane) => Some((plane.layout.normal, plane.slice)),
            Sight::Volume(_) => None,
        };
        (self.viewport.id, self.time, slice)
    }

    /// The level that is shown once everything has arrived. `None` if there is nothing to see.
    pub(crate) fn level(&self) -> Option<u32> {
        self.choice.levels.first().map(|seen| seen.level)
    }

    /// Samples in the chunks that the wanted level needs.
    pub(crate) fn cost(&self) -> u64 {
        self.choice.levels.first().map_or(0, |seen| self.cost_of(seen))
    }

    /// Whether the wanted level is here before the coarsest one would be. A file often has each
    /// slice in a chunk of its own, and coarse levels in thick ones.
    pub(crate) fn is_cheaper_than_coarse(&self) -> bool {
        match self.choice.levels.as_slice() {
            [wanted, .., coarsest] => self.cost_of(wanted) < self.cost_of(coarsest),
            _ => false,
        }
    }

    /// Whether the level in between is here sooner than the wanted one. That is not so if it is in
    /// thicker chunks.
    pub(crate) fn has_cheap_preview(&self) -> bool {
        let cost = |wanted| {
            let mut loaded = self.choice.loaded();
            loaded.find(|(purpose, _)| *purpose == wanted).map(|(_, seen)| self.cost_of(seen))
        };
        cost(Purpose::Preview) < cost(Purpose::Wanted)
    }

    fn cost_of(&self, seen: &InSight) -> u64 {
        let Some(level) = self.in_chunks(seen.level) else { return 0 };
        let first = seen.window.min * self.brick.size();
        let end = first + seen.window.dims * self.brick.size();
        let mut samples = level.samples_touched(first, end);
        // The last chunk may be smaller. If it counted as less, the slices beside this one would
        // change their level when somebody reaches it.
        if let Some(axis) = self.normal().map(Axis::index) {
            let chunks = level.chunks_touched(first, end)[axis];
            samples[axis] = chunks.saturating_mul(level.chunk_size()[axis]);
        }
        self.samples_in_chunks(&level, samples)
    }

    /// The same for all of a level.
    pub(crate) fn cost_of_all(&self, level: u32) -> u64 {
        let level = self.in_chunks(level);
        level.map_or(0, |level| self.samples_in_chunks(&level, level.geometry.size))
    }

    /// A level in the chunks that its bricks are cut from.
    fn in_chunks(&self, level: u32) -> Option<Level> {
        let level = self.subject.info.levels.get(level as usize)?;
        Some(level.cut_across(self.brick.normal()))
    }

    /// Samples in chunks that have so many along each axis. Channels and time points in the same
    /// chunk arrive together, whether they are shown or not.
    fn samples_in_chunks(&self, level: &Level, samples: UVec3) -> u64 {
        let Subject { info, view, .. } = self.subject;
        let chunk_of = |channel: u32| channel / level.chunk.c.max(1);
        let arriving = (0..).zip(&info.channels).filter(|(channel, _)| {
            view.channels.iter().any(|shown| chunk_of(shown.channel) == chunk_of(*channel))
        });
        let channels = arriving.count() as u64;
        let times = level.chunk.t.min(info.times).max(1);
        num::volume(samples).saturating_mul(channels).saturating_mul(times.into())
    }

    /// Whether all of the wanted level is there, in sight or not.
    pub(crate) fn has_whole_level(&self, atlas: &Atlas) -> bool {
        self.level().is_some_and(|level| {
            let dims = self.brick.grid(self.geometry(level).size);
            let mut bricks = BrickBox { min: UVec3::ZERO, dims }.bricks();
            let is_there = |id: BrickId| resident(self.subject, atlas, &id).is_some();
            let channels = &self.subject.view.channels;
            bricks.all(|at| channels.iter().all(|it| is_there(self.id(it.channel, level, at))))
        })
    }

    /// Whether this is a slice of a level that has chunks of its own for it, and yet is cut from
    /// what a volume has brought.
    pub(crate) fn is_from_volume(&self) -> bool {
        let level = self.level().and_then(|level| self.subject.info.levels.get(level as usize));
        let own = level.zip(self.normal()).and_then(|(level, across)| level.across[across.index()]);
        own.is_some() && self.brick.normal().is_none()
    }

    /// Whether the server has to compute a level.
    pub(crate) fn is_computed(&self, seen: &InSight) -> bool {
        self.subject.info.levels.get(seen.level as usize).is_some_and(|level| level.computed)
    }

    /// Samples that the server reads from the file for a level. What it computes takes many of
    /// level 0 for each, and a few columns of a slice across x take whole rows.
    pub(crate) fn reads(&self, seen: &InSight) -> u64 {
        let Some(level) = self.subject.info.levels.get(seen.level as usize) else { return 0 };
        let width = |level: &Level| level.chunk_size().x;
        let each = match self.brick.normal() {
            _ if level.computed => num::ceil_u32(level.geometry.scale.element_product()),
            across @ Some(Axis::X) => width(level).div_ceil(width(&level.cut_across(across))),
            _ => 1,
        };
        self.cost_of(seen).saturating_mul(each.into())
    }

    /// Whether it can be shown coarser.
    pub(crate) fn has_coarser(&self) -> bool {
        self.choice.levels.len() > 1
    }

    /// The same at the next coarser level.
    pub(crate) fn coarser(&self) -> Self {
        let mut scene = self.clone();
        // Some of the better ones may be left out already, because they do not fit into memory.
        while scene.level() == self.level() && scene.has_coarser() {
            scene.coarser = Some(scene.coarser.unwrap_or(0) + 1);
            scene.choice = Rc::new(scene.sight.choose(scene.brick, scene.room, scene.coarser));
        }
        scene
    }

    /// Samples in the chunks that the levels to load need for each step of what plays, by level. A
    /// chunk may have several steps.
    pub(crate) fn costs_per_step(
        &self,
        playing: Playing,
    ) -> impl Iterator<Item = (u32, [u64; 2])> + '_ {
        let info = self.subject.info;
        self.choice.loaded().filter_map(move |(_, seen)| {
            let level = info.levels.get(seen.level as usize)?;
            let (steps, all) = match playing.normal() {
                None => (f64::from(level.chunk.t), info.times),
                Some(axis) => {
                    let chunk = level.cut_across(self.brick.normal()).chunk;
                    let samples = UVec3::new(chunk.x, chunk.y, chunk.z)[axis.index()];
                    let scale = level.geometry.scale[axis.index()];
                    (f64::from(samples) * scale, info.size()[axis.index()])
                }
            };
            let steps = u64::from(num::ceil_u32(steps).clamp(1, all.max(1)));
            let costs = [self.cost_of(seen), self.cost_of_all(seen.level)];
            Some((seen.level, costs.map(|cost| cost / steps)))
        })
    }

    /// The same slice for somebody who goes from one to the next.
    ///
    /// Level 0 may be less to load than the level that suits the pixels, because the server computes
    /// that one in boxes that hold many slices. But then the next slices have to be loaded, too. So
    /// it shows the other one if level 0 [`is_late`](Self::is_late), or if that is there already.
    /// `there` tells whether a brick is.
    pub(crate) fn in_time(self, there: impl Fn(&BrickId) -> bool) -> Self {
        let is_whole = |scene: &Self| {
            let wanted = scene.choice.levels.first();
            wanted.is_some_and(|seen| scene.every_id(seen).all(|id| there(&id)))
        };
        if !self.choice.is_lighter || is_whole(&self) {
            return self;
        }
        let choice = Rc::new(self.sight.choose(self.brick, self.room, Some(0)));
        let best = Self { choice, ..self.clone() };
        if self.is_late || is_whole(&best) { best } else { self }
    }

    /// The same viewport at another moment, [in time](Self::in_time).
    pub(crate) fn at(&self, moment: Moment, there: impl Fn(&BrickId) -> bool) -> Self {
        let mut scene = Self { time: moment.time, ..self.clone() };
        if let Sight::Plane(plane) = &*self.sight {
            let slice = moment.slices[plane.layout.normal.index()];
            if slice != plane.slice {
                let sight = Sight::Plane(plane.at(slice));
                scene.choice = Rc::new(sight.choose(self.brick, self.room, self.coarser));
                scene.sight = Rc::new(sight);
            }
        }
        scene.in_time(there)
    }

    /// The axis across the slice, or `None` for a volume.
    pub(crate) fn normal(&self) -> Option<Axis> {
        self.viewport.look.normal()
    }

    pub(crate) fn geometry(&self, level: u32) -> LevelGeometry {
        self.subject
            .info
            .levels
            .get(level as usize)
            .map_or(LevelGeometry::base(UVec3::ONE), |level| level.geometry)
    }

    pub(crate) fn id(&self, channel: u32, level: u32, coord: UVec3) -> BrickId {
        (self.brick, BrickKey { time: self.time, channel, level, coord: coord.to_array() })
    }

    /// The bricks of one channel that are in sight.
    pub(crate) fn ids(&self, seen: &InSight, channel: u32) -> impl Iterator<Item = BrickId> {
        seen.bricks.iter().map(move |&coord| self.id(channel, seen.level, coord))
    }

    /// The bricks of one channel that are in sight at any level, loaded or not.
    pub(crate) fn every_level(&self, channel: u32) -> impl Iterator<Item = BrickId> {
        self.choice.levels.iter().flat_map(move |seen| self.ids(seen, channel))
    }

    /// The bricks of every channel that are in sight, from the middle outwards.
    pub(crate) fn every_id(&self, seen: &InSight) -> impl Iterator<Item = BrickId> {
        let channels = &self.subject.view.channels;
        seen.bricks.iter().flat_map(move |&coord| {
            channels.iter().map(move |channel| self.id(channel.channel, seen.level, coord))
        })
    }

    /// Those that are needed for something to see.
    pub(crate) fn first_ids(&self) -> impl Iterator<Item = BrickId> {
        self.choice.levels.last().into_iter().flat_map(|seen| self.every_id(seen))
    }

    /// The finest of the coarser levels that is complete for a channel. `there` tells whether a
    /// brick is.
    pub(crate) fn stand_in(
        &self,
        channel: u32,
        there: impl Fn(&BrickId) -> bool,
    ) -> Option<&InSight> {
        let mut coarser = self.choice.levels.iter().skip(1);
        coarser.find(|seen| self.ids(seen, channel).all(|id| there(&id)))
    }

    /// Whether any of the data is in sight. Bricks of the coarser levels reach further, so some of
    /// them may be, even if nothing of the wanted level is.
    pub(crate) fn has_data(&self) -> bool {
        self.choice.levels.first().is_some_and(|wanted| !wanted.bricks.is_empty())
    }

    /// Whether a channel hides the others where it has a hole. Out of sight there are none.
    pub(crate) fn can_hide(&self) -> bool {
        self.has_data() && (matches!(*self.sight, Sight::Plane(_)) || self.is_mixed())
    }

    /// Whether every ray looks at all channels together. For a maximum or a mean, it looks at one
    /// after the other.
    fn is_mixed(&self) -> bool {
        let mode = self.subject.view.volume.mode;
        matches!(*self.sight, Sight::Volume(_))
            && matches!(mode, VolumeMode::Composite | VolumeMode::Surface)
    }

    /// Whether something of a channel can be drawn.
    pub(crate) fn has_part(&self, channel: u32, is_there: impl Fn(&BrickId) -> bool) -> bool {
        // The coarsest level has the fewest bricks.
        self.choice.levels.iter().rev().any(|seen| self.ids(seen, channel).any(|id| is_there(&id)))
    }

    /// Whether there is a place where all of these channels can be drawn.
    pub(crate) fn has_place(&self, channels: &[u32], is_there: impl Fn(&BrickId) -> bool) -> bool {
        let is_whole = |level: u32, coord: UVec3| {
            channels.iter().all(|channel| is_there(&self.id(*channel, level, coord)))
        };
        let mut levels = self.choice.levels.iter().rev();
        levels.any(|seen| seen.bricks.iter().any(|coord| is_whole(seen.level, *coord)))
    }

    /// Whether a channel can be drawn without holes.
    pub(crate) fn covers(&self, channel: u32, there: impl Fn(&BrickId) -> bool) -> bool {
        let mut levels = self.choice.levels.iter().rev().peekable();
        // The coarsest level has the fewest bricks.
        levels.peek().is_none() || levels.any(|seen| self.ids(seen, channel).all(|id| there(&id)))
    }

    /// Whether all the details of a channel are there.
    pub(crate) fn is_sharp(&self, channel: u32, there: impl Fn(&BrickId) -> bool) -> bool {
        let wanted = self.choice.levels.first();
        wanted.is_none_or(|seen| self.ids(seen, channel).all(|id| there(&id)))
    }

    /// Writes the pass that shows these channels. Their windows are known.
    ///
    /// Once every brick of a level is there, coarser levels are left out. The pass then stays the
    /// same when they come and go.
    ///
    /// A program that looks at channels together is made for so many of them. The others take part
    /// in it without values, so that nobody has to wait for another program when one appears.
    pub(crate) fn pass(&self, atlas: &Atlas, channels: &[u32]) -> Pass {
        let Subject { info, view, stage } = self.subject;
        let labels = info.semantics == Semantics::Labels;
        let is_mixed = self.is_mixed();
        let tone = |channel: &ChannelView| {
            self.tone(channel).filter(|_| channels.contains(&channel.channel))
        };
        let channels: Vec<(&ChannelView, Option<Tone>)> = view
            .channels
            .iter()
            .map(|channel| (channel, tone(channel)))
            .filter(|(_, tone)| tone.is_some() || is_mixed)
            .collect();

        let mut levels: Vec<&InSight> = Vec::with_capacity(self.choice.levels.len());
        let mut windows = Vec::with_capacity(levels.capacity());
        let mut pages = Vec::new();
        for seen in &self.choice.levels {
            let mut is_complete = true;
            let window = PageWindow {
                level: seen.level,
                min: seen.window.min,
                dims: seen.window.dims,
                first: u32::try_from(pages.len()).unwrap_or(u32::MAX),
                size: self.geometry(seen.level).size,
            };
            for (number, (channel, tone)) in (0..).zip(&channels) {
                let end = pages.len() + window.stride() as usize;
                let Some(tone) = tone else {
                    pages.resize(end, PageEntry::MISSING);
                    continue;
                };
                pages.resize(end, PageEntry::UNMAPPED);
                for &coord in &seen.bricks {
                    let id = self.id(channel.channel, seen.level, coord);
                    let brick = resident(self.subject, atlas, &id);
                    is_complete &= brick.is_some();
                    let entry = window.index(number, coord).and_then(|i| pages.get_mut(i as usize));
                    let (Some(entry), Some(brick)) = (entry, brick) else { continue };
                    let peak = || self.peak(*tone, &brick.stats, labels);
                    *entry = match brick.place {
                        Place::Missing => PageEntry::MISSING,
                        Place::Constant(code) if labels => {
                            PageEntry::constant_label(label_of(code))
                        }
                        Place::Constant(code) => PageEntry::constant(narrow(code), peak()),
                        Place::Atlas(origin) => PageEntry::resident(origin, peak()),
                    };
                }
            }
            if !seen.bricks.is_empty() {
                levels.push(seen);
                windows.push(window);
            }
            if is_complete {
                break;
            }
        }

        Pass {
            id: self.viewport.id,
            rect: self.rect,
            background: self.viewport.background,
            pending: stage.pending,
            brick: self.brick,
            windows,
            pages,
            channels: channels.iter().map(|(channel, tone)| self.channel(channel, *tone)).collect(),
            mixing: view.mixing,
            labels,
            // Floats carry their own mark for missing samples.
            no_data: info.no_data.filter(|_| info.voxel != VoxelType::F32),
            filter: match &*self.sight {
                Sight::Plane(_) => filter(view.interpolation),
                Sight::Volume(_) => filter(view.volume.interpolation),
            },
            kind: match &*self.sight {
                Sight::Plane(sight) => PassKind::Plane(self.plane(sight, &levels)),
                Sight::Volume(sight) => PassKind::Volume(self.volume(sight, &levels, labels)),
            },
        }
    }

    fn channel(&self, channel: &ChannelView, tone: Option<Tone>) -> Channel {
        let shown = channel_of(channel, tone);
        // A volume is not drawn again when marks are switched on. It looks at interpolated values, and
        // the number of a label is compared with nothing.
        let is_slice = matches!(*self.sight, Sight::Plane(_))
            && self.subject.info.semantics != Semantics::Labels;
        Channel { marks: shown.marks && is_slice, compares: shown.compares && is_slice, ..shown }
    }

    fn tone(&self, channel: &ChannelView) -> Option<Tone> {
        let info = self.subject.info.channels.get(channel.channel as usize);
        channel.tone(info.map(|info| info.scale).unwrap_or_default())
    }

    /// What no sample of a brick exceeds: see [`PageEntry::peak`].
    fn peak(&self, tone: Tone, stats: &BrickStats, labels: bool) -> u8 {
        let Some((low, high)) = stats.range else { return 0 };
        if labels {
            return if low < 0.0 || high > 0.0 { 255 } else { 0 };
        }
        if matches!(*self.sight, Sight::Plane(_)) {
            return 255;
        }
        // A projection finds the largest physical value first. The rest of the tone follows.
        let tone = match self.subject.view.volume.mode {
            VolumeMode::Maximum | VolumeMode::Mean => Tone { gamma: 1.0, invert: false, ..tone },
            VolumeMode::Composite | VolumeMode::Surface => tone,
        };
        let peak = tone.apply(low).max(tone.apply(high));
        // A little more, so that `f32` in a shader does not come out above it.
        let [rounded, ..] = num::ceil_u32((peak * 255.0 + 1e-3).min(255.0)).to_le_bytes();
        rounded
    }

    fn plane(&self, sight: &PlaneSight<'_>, levels: &[&InSight]) -> PlanePass {
        let layout = sight.layout;
        let grid = |level: &LevelGeometry| PlaneGrid {
            corner: layout.pick(level.from_base(sight.frame.origin)),
            step: layout.pick((sight.frame.du + sight.frame.dv) / level.scale),
            size: UVec2::new(
                level.size[layout.right.axis.index()],
                level.size[layout.down.axis.index()],
            ),
        };
        PlanePass {
            layout,
            base: grid(&LevelGeometry::base(self.subject.info.size())),
            levels: levels
                .iter()
                .filter_map(|seen| {
                    let level = self.geometry(seen.level);
                    let slices = sight.slices(&level)?;
                    Some(PlaneLevel {
                        grid: grid(&level),
                        first: slices.first,
                        count: slices.count,
                        ends: Vec2::new(narrow(slices.ends.x), narrow(slices.ends.y)),
                    })
                })
                .collect(),
            projection: sight.slab.projection,
            every: 1,
        }
    }

    fn volume(&self, sight: &VolumeSight<'_>, levels: &[&InSight], labels: bool) -> VolumePass {
        let space = &self.subject.info.space;
        let style = &self.subject.view.volume;
        let first = self.geometry(levels.first().map_or(0, |seen| seen.level));
        let world = space.index_to_world.matrix3 * DMat3::from_diagonal(first.scale);
        VolumePass {
            levels: levels
                .iter()
                .map(|seen| {
                    let level = self.geometry(seen.level);
                    let (first_sample, last_sample) = sight.samples(&level);
                    VolumeLevel {
                        scale: first.scale / level.scale,
                        offset: (first.offset - level.offset) / level.scale,
                        first: first_sample,
                        last: last_sample,
                    }
                })
                .collect(),
            rays: Rays {
                origin: first.from_base(sight.rays.origin),
                origin_du: sight.rays.origin_du / first.scale,
                origin_dv: sight.rays.origin_dv / first.scale,
                direction: sight.rays.direction / first.scale,
                direction_du: sight.rays.direction_du / first.scale,
                direction_dv: sight.rays.direction_dv / first.scale,
            },
            rays_per_pixel: if labels { 1 } else { sight.rays_per_pixel(&first) },
            from_eye: sight.camera.perspective().is_some(),
            low: first.from_base(sight.low),
            high: first.from_base(sight.high),
            faces: self.faces(sight, &first, labels),
            mode: style.mode,
            plane_distance: VolumePass::distance(style.mode),
            extinction: narrow(style.density / space.finest_spacing()),
            floor: narrow(style.floor),
            // Flat matter can be exactly as bright as the threshold.
            threshold: narrow(style.surface - num::EDGE),
            lighting: narrow(style.lighting),
            finest: narrow(space.finest_spacing()),
            to_world: world.as_mat3(),
            gradient_to_world: world.inverse().transpose().as_mat3(),
        }
    }

    /// The samples that the cuts through the data expose.
    fn faces(
        &self,
        sight: &VolumeSight<'_>,
        first: &LevelGeometry,
        labels: bool,
    ) -> [Option<u32>; 6] {
        let style = &self.subject.view.volume;
        if !style.cut_faces || style.mode != VolumeMode::Composite || labels {
            return [None; 6];
        }
        let size = self.subject.info.size().as_dvec3();
        let (from, to) = sight.samples(first);
        // The samples of the level that show the first and the last slice inside. Not every
        // slice has one of its own.
        let near = num::nearest_samples(first.from_base(sight.low + 0.5));
        let far = num::nearest_samples(first.from_base(sight.high - 0.5));
        let face = |axis: Axis| {
            let i = axis.index();
            let inside = |sample: i32| num::to_u32(sample).clamp(from[i], to[i]);
            [
                (sight.low[i] > 0.0).then(|| inside(near[i])),
                (sight.high[i] < size[i] - 1.0).then(|| inside(far[i])),
            ]
        };
        let [[a, b], [c, d], [e, f]] = Axis::ALL.map(face);
        [a, b, c, d, e, f]
    }

    /// Adds the lines that show where the slices in the other viewports are.
    pub(crate) fn lines(&self, moment: Moment, lines: &mut Vec<Line>) {
        let Subject { info, view, stage } = self.subject;
        if !view.crosshair {
            return;
        }
        let is_shown = |axis: Axis| stage.viewports.iter().any(|v| v.look.normal() == Some(axis));
        let mut pen = Pen::default();
        match &*self.sight {
            Sight::Plane(sight) => {
                let seen = (&sight.frame, sight.extent);
                pen.crosshair(seen, sight.layout, view.focus, is_shown);
            }
            Sight::Volume(sight) => {
                for normal in Axis::ALL.into_iter().filter(|axis| is_shown(*axis)) {
                    let slice = f64::from(moment.slices[normal.index()]);
                    pen.slice(info, (&sight.camera, sight.extent), normal, slice);
                }
            }
        }
        pen.finish(self.rect, stage.pixel_ratio, stage.lines, lines);
    }
}

const fn filter(interpolation: Interpolation) -> Filter {
    match interpolation {
        Interpolation::Nearest => Filter::Nearest,
        Interpolation::Linear => Filter::Linear,
    }
}

fn channel_of(channel: &ChannelView, tone: Option<Tone>) -> Channel {
    // Without values, any will do.
    let any = Tone { window: CodeWindow { zero: 0.0, one: 1.0 }, gamma: 1.0, invert: false };
    let tone = tone.unwrap_or(any);
    let zero = narrow(tone.window.zero);
    Channel {
        zero: [zero, narrow(tone.window.zero - f64::from(zero))],
        gain: narrow(tone.window.gain()),
        exponent: narrow(tone.exponent()),
        invert: tone.invert,
        color: channel.color,
        marks: channel.marks,
        compares: tone.window.is_threshold(),
    }
}

/// The rectangle of a viewport in device pixels, cut to the canvas.
pub(crate) fn device_rect(viewport: &Viewport, pixel_ratio: f64, canvas: UVec2) -> Rect {
    let edge = |logical: f64, limit: u32| {
        num::ceil_u32((logical * pixel_ratio).round().max(0.0)).min(limit)
    };
    let min = UVec2::new(edge(viewport.x, canvas.x), edge(viewport.y, canvas.y));
    let max = UVec2::new(
        edge(viewport.x + viewport.width, canvas.x),
        edge(viewport.y + viewport.height, canvas.y),
    );
    Rect { min, size: max.saturating_sub(min) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cameras::Cameras,
        frame::AtlasSpec,
        testing::{ROUND, computed, look_at, source},
    };
    use lens_core::{
        BrickStats, SourceInfo, Space,
        camera::Viewpoint,
        glam::{DVec2, DVec3},
        tone::ValueScale,
        view::{Gesture, Look, Stage, View},
    };
    use proptest::prelude::*;

    struct Setup {
        info: SourceInfo,
        view: View,
        stage: Stage,
        gestures: Vec<Gesture>,
        /// In degrees. Without one, rays are parallel.
        field_of_view: Option<f64>,
    }

    impl Setup {
        fn new(size: UVec3, look: Look) -> Self {
            let info = source(size, &ROUND);
            let (view, stage) = look_at(&info, &[look]);
            Self { info, view, stage, gestures: Vec::new(), field_of_view: None }
        }

        /// The pass with nothing in memory.
        fn pass(&self) -> Pass {
            let subject = Subject { info: &self.info, view: &self.view, stage: &self.stage };
            let mut cameras = Cameras::default();
            cameras.meet(subject);
            for gesture in &self.gestures {
                cameras.gesture(subject, 0, *gesture);
            }
            let mut camera = cameras.eye(self.stage.viewports[0].look).unwrap().camera;
            if let Camera::Volume(camera) = &mut camera {
                camera.field_of_view = self.field_of_view;
            }
            let moment = Moment::of(&self.info, &self.view);
            let brick = BrickShape::CUBE;
            let scene =
                Scene::new(subject, &self.stage.viewports[0], camera, moment, (brick, 1 << 20));
            let atlas = Atlas::new(AtlasSpec { pages: UVec3::ONE, voxel: self.info.voxel });
            scene.unwrap().pass(&atlas, &[0])
        }

        fn volume(&self) -> VolumePass {
            match self.pass().kind {
                PassKind::Volume(volume) => volume,
                PassKind::Plane(_) => panic!("not a volume"),
            }
        }
    }

    /// Blue was pushed out of memory.
    #[test]
    fn a_brick_of_a_picture_is_there_with_all_its_colours() {
        let mut info = source(UVec3::splat(64), &ROUND);
        info.channels.resize(3, info.channels[0].clone());
        let mut atlas = Atlas::new(AtlasSpec { pages: UVec3::ONE, voxel: info.voxel });
        let brick =
            |channel| (BrickShape::CUBE, BrickKey { time: 0, channel, level: 0, coord: [0, 0, 0] });
        let range = Some((1.0, 1.0));
        let stats = BrickStats { range, has_missing: false, absent: false, parts: 0 };
        for channel in [0, 1] {
            atlas.arrive(brick(channel), stats);
        }
        for (semantics, expected) in
            [(Semantics::Intensity, [true, true, false]), (Semantics::Rgb, [false; 3])]
        {
            info.semantics = semantics;
            let (view, stage) = look_at(&info, &[Look::Z]);
            let subject = Subject { info: &info, view: &view, stage: &stage };
            let found = [0, 1, 2].map(|channel| resident(subject, &atlas, &brick(channel)));
            assert_eq!(found.map(|brick| brick.is_some()), expected, "{semantics:?}");
        }
    }

    /// The server computes the smaller levels in boxes of 32 slices.
    #[test]
    fn a_slice_comes_from_the_level_that_is_here_in_time() {
        let flat = [1, 2, 4].map(|edge| UVec3::new(edge, edge, 1));
        let info = computed(UVec3::new(1024, 1024, 64), &flat);
        let (view, stage) = look_at(&info, &[Look::Z]);
        let subject = Subject { info: &info, view: &view, stage: &stage };
        let mut cameras = Cameras::default();
        cameras.meet(subject);
        let (moment, brick) = (Moment::of(&info, &view), BrickShape::planar(Axis::Z));
        let camera = cameras.eye(Look::Z).unwrap().camera;
        let scene =
            Scene::new(subject, &stage.viewports[0], camera, moment, (brick, 1000)).unwrap();
        let level = |is_late, there: &[u32]| {
            let scene = Scene { is_late, ..scene.clone() };
            scene.in_time(|(_, key)| there.contains(&key.level)).level()
        };
        assert_eq!(level(false, &[2]), Some(0), "that is the least to load");
        assert_eq!(level(false, &[2, 1]), Some(1), "there is nothing to load");
        assert_eq!(level(true, &[2]), Some(1), "the next slices come with it");
        assert_eq!(level(true, &[2, 1, 0]), Some(0), "nobody waits for it");
    }

    #[test]
    fn narrow_windows_on_large_values_stay_exact() {
        let tone = |low, high| {
            let mut setup = Setup::new(UVec3::splat(64), Look::Z);
            setup.view.channels[0].window = Some(lens_core::Window::new(low, high));
            setup.pass().channels[0]
        };
        // 2^24 + 1 has no `f32`.
        let channel = tone(16_777_217.0, 16_777_219.0);
        assert_eq!(channel.zero, [16_777_216.0, 1.0]);
        assert_eq!(channel.gain, 0.5);
        assert_eq!(tone(10.0, 110.0).zero, [10.0, 0.0]);
    }

    #[test]
    fn negative_slopes_turn_the_gain() {
        let mut setup = Setup::new(UVec3::splat(64), Look::Z);
        setup.info.channels[0].scale = ValueScale::new(-2.0, 100.0).unwrap();
        setup.view.channels[0].window = Some(lens_core::Window::new(0.0, 50.0));
        let channel = setup.pass().channels[0];
        assert_eq!((channel.zero, channel.gain), ([50.0, 0.0], -1.0 / 25.0));
    }

    #[test]
    fn cut_faces_show_the_first_slice_inside() {
        let mut setup = Setup::new(UVec3::splat(64), Look::Volume);
        setup.view.volume.mode = VolumeMode::Composite;
        setup.view.volume.clip = [[0.25, 1.0], [0.0, 0.5], [0.0, 1.0]];
        setup.view.volume.detail = lens_core::view::Detail::Full;
        let volume = setup.volume();
        assert_eq!(volume.faces, [Some(16), None, None, Some(31), None, None]);
        assert_eq!((volume.low.x, volume.high.y), (15.5, 31.5));
        assert_eq!((volume.levels[0].first.x, volume.levels[0].last.y), (16, 31));
        setup.view.volume.mode = VolumeMode::Maximum;
        assert_eq!(setup.volume().faces, [None; 6]);
    }

    #[test]
    fn little_is_drawn_beside_the_box() {
        let setup = Setup::new(UVec3::new(300, 200, 90), Look::Volume);
        let pass =
            Setup { gestures: vec![Gesture::Look { from: Viewpoint::Front }], ..setup }.pass();
        let PassKind::Volume(volume) = &pass.kind else { panic!() };
        let covered = volume.covered(pass.rect.size);
        // The extent of the box in a straight view, in pixels.
        let step = volume.rays.origin_du.abs().max_element();
        let sides = (volume.high - volume.low) / step;
        let wide = covered.size.as_dvec2();
        assert!((sides.x..sides.x + 5.0).contains(&wide.x), "{wide} for {sides}");
        assert!((wide.y - sides.y).min((wide.y - sides.z).abs()) < 5.0, "{wide} for {sides}");
    }

    /// A level made of every fourth slice can end before the last one.
    #[test]
    fn cut_faces_show_the_nearest_slice_that_a_level_has() {
        let mut setup = Setup::new(UVec3::new(4096, 4096, 24), Look::Volume);
        for level in &mut setup.info.levels {
            level.geometry.offset = DVec3::ZERO;
        }
        setup.view.volume.mode = VolumeMode::Composite;
        setup.view.volume.clip[2] = [1.0, 1.0];
        let volume = setup.volume();
        let last = volume.levels[0].last.z;
        assert!(last < 12, "a coarser level is shown");
        assert_eq!(volume.faces, [None, None, None, None, Some(last), None]);
    }

    proptest! {
        /// The rays of a pass run through the same places as those of the camera.
        #[test]
        fn rays_keep_their_place(
            turn_x in -400.0_f64..400.0, turn_y in -400.0_f64..400.0, zoom in 0.5_f64..200.0,
            px in 0_u32..400, py in 0_u32..300, t in -1.0_f64..1.0, thick in 1.0_f64..5.0,
            anchor in 0.0_f64..400.0,
        ) {
            let mut setup = Setup::new(UVec3::splat(16_000), Look::Volume);
            setup.info.space = Space::from_spacing(DVec3::new(0.3, 0.3, 0.3 * thick), None);
            setup.gestures = vec![
                Gesture::Orbit { dx: turn_x, dy: turn_y },
                Gesture::Zoom { factor: zoom, x: anchor, y: 100.0 },
            ];
            let subject =
                Subject { info: &setup.info, view: &setup.view, stage: &setup.stage };
            let mut cameras = Cameras::default();
            cameras.meet(subject);
            for gesture in &setup.gestures {
                cameras.gesture(subject, 0, *gesture);
            }
            let Camera::Volume(camera) = cameras.eye(Look::Volume).unwrap().camera else {
                panic!()
            };
            let extent = setup.stage.viewports[0].extent(1.0);
            let at = DVec2::new(f64::from(px) + 0.5, f64::from(py) + 0.5);
            let (o, d) = camera.rays(&setup.info.space, extent).at(at);

            let pass = setup.pass();
            let PassKind::Volume(volume) = &pass.kind else { panic!() };
            let t = t * 5000.0;
            for (window, seen) in pass.windows.iter().zip(&volume.levels) {
                let level = setup.info.levels[window.level as usize].geometry;
                let (o_first, d_first) = volume.rays.at(at);
                let drawn = (o_first + d_first * t) * seen.scale + seen.offset;
                let error = (drawn - level.from_base(o + d * t)).abs().max_element();
                prop_assert!(error < 1e-6, "{error}");
            }
        }

        /// Pixels outside of what a pass covers are not drawn, so their rays must miss the box.
        #[test]
        fn every_ray_that_meets_the_box_is_drawn(
            turn_x in -400.0_f64..400.0, turn_y in -400.0_f64..400.0, zoom in 0.05_f64..9.0,
            anchor in 0.0_f64..400.0, cut in 0.0_f64..0.9, angle in 0.0_f64..90.0,
        ) {
            let mut setup = Setup::new(UVec3::new(300, 200, 90), Look::Volume);
            setup.view.volume.clip[0] = [cut, cut + 0.1];
            setup.view.volume.clip[2] = [0.0, 1.0 - cut];
            setup.view.volume.detail = lens_core::view::Detail::Full;
            setup.gestures = vec![
                Gesture::Orbit { dx: turn_x, dy: turn_y },
                Gesture::Zoom { factor: zoom, x: anchor, y: 100.0 },
            ];
            // Half of the cameras are in perspective, some of them inside the data.
            setup.field_of_view = (angle > 45.0).then_some(angle - 30.0);
            let pass = setup.pass();
            let PassKind::Volume(volume) = &pass.kind else { panic!() };
            let covered = volume.covered(pass.rect.size);
            for y in 0..pass.rect.size.y {
                for x in 0..pass.rect.size.x {
                    let (o, d) = volume.rays.at(DVec2::new(f64::from(x), f64::from(y)) + 0.5);
                    let (a, b) = ((volume.low - o) / d, (volume.high - o) / d);
                    let from = if volume.from_eye { 0.0 } else { f64::NEG_INFINITY };
                    let enter = a.min(b).max_element().max(from);
                    if enter < a.max(b).min_element() {
                        let inside = UVec2::new(x, y).wrapping_sub(covered.min);
                        prop_assert!(inside.cmplt(covered.size).all(), "{x} {y} {covered:?}");
                    }
                }
            }
        }
    }
}
