//! What the interface is told about the picture.

use lens_core::{
    Direction, Failure, Reduction, SourceInfo,
    camera::{PlaneCamera, PlaneFrame, Viewpoint},
    glam::UVec2,
    scale_bar::ScaleBar,
    view::{Camera, Ignored},
};
use serde::Serialize;

use crate::{
    atlas::{Atlas, BrickId},
    blocks::Blocks,
    cameras::{Eye, scale_of},
    loading::Loader,
    moments::Moment,
    scene::Scene,
    sight::Sight,
};

/// What is on screen. The interface shows it next to the picture.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Report {
    /// One entry for every viewport that has pixels. They tell about what the view asks for,
    /// which may not have arrived.
    pub viewports: Vec<ViewportReport>,
    /// The time point and the slices on the canvas. While others load or are drawn, these are the
    /// previous ones. Whoever draws keeps them until every picture of the new ones is there.
    pub shown: Moment,
    /// The channels that are drawn, in all viewports or in some of them. Others are missing until
    /// they can be shown without holes.
    pub channels: Vec<u32>,
    /// What the view asks for and the source does not have.
    pub ignored: Vec<Ignored>,
    /// Requests in progress.
    pub loading: usize,
    /// The most serious reason why something in sight does not arrive.
    pub problem: Option<Failure>,
    /// Whether the canvas still has the picture of a source that was left, and nothing of this
    /// one. Whoever draws fills this in.
    pub keeps_picture: bool,
}

/// How far the picture in a viewport is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    /// Some of it has nothing to show yet, or nothing has been drawn.
    Loading,
    /// Coarser data stands in for some of it.
    Preview,
    /// Everything has arrived.
    Complete,
    /// Nothing more will arrive, although something is missing.
    Incomplete,
}

/// What one viewport shows.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewportReport {
    /// The viewport.
    pub id: u32,
    /// How far it is.
    pub state: State,
    /// Whether the picture that `docs/picture.md` defines is on screen. Before that it is
    /// a preview, drawn faster, or a picture of the moment before. A plan only says that it is
    /// not the latter. Whoever draws knows the rest.
    pub exact: bool,
    /// Its camera.
    pub camera: Camera,
    /// Whether the camera still shows everything, and follows the size of the viewport.
    pub fitted: bool,
    /// Only for a volume: the standard viewpoint that it is seen from, until somebody turns it.
    pub from: Option<Viewpoint>,
    /// Device pixels per level-0 sample, along the axis with the finest samples.
    pub zoom: f64,
    /// A length to draw next to the picture. A perspective view has none, because there a
    /// length is right at one depth only.
    pub scale_bar: Option<ScaleBar>,
    /// The resolution.
    pub detail: DetailReport,
    /// Only for slices.
    pub plane: Option<PlaneReport>,
    /// One entry for every channel of the view.
    pub channels: Vec<ChannelReport>,
}

/// The resolution of a picture.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DetailReport {
    /// The level that is shown once everything has arrived.
    pub level: u32,
    /// Level-0 samples per sample of `level`, along x, y and z.
    pub factor: [f64; 3],
    /// How the samples of `level` were made.
    pub reduction: Reduction,
    /// Whether a finer level would suit the pixels but does not fit into memory.
    pub limited: bool,
    /// Whether a slice is shown coarser than its pixels ask for, so that a phone loads less.
    pub saving: Option<Saving>,
    /// Whether it is shown coarser than otherwise because it plays, so that every step comes in time.
    pub keeps_pace: bool,
}

/// What a phone does about a slice that costs too much beside other pictures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Saving {
    /// It is shown coarser.
    On,
    /// It would be, but the view asks for all of it.
    Off,
}

/// Where a slice lies.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaneReport {
    /// The level-0 position under every logical pixel of the canvas, counted from the corner
    /// of the canvas.
    pub frame: PlaneFrame,
    /// The level-0 slices that the picture stands for: the first one and their number.
    pub slices: [u32; 2],
    /// What lies at the left, right, top and bottom edge in a patient.
    pub edges: Option<[Direction; 4]>,
    /// Whether it is cut from what a volume has brought of level 0, and not from the chunks that
    /// are there for slices across this axis. Only the usual chunks have been loaded then.
    pub from_volume: bool,
}

/// The bricks of one channel in sight, at the wanted level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChannelReport {
    /// The channel.
    pub channel: u32,
    /// All of them.
    pub wanted: u32,
    /// Those that will still arrive.
    pub pending: u32,
    /// Those that could not be loaded.
    pub failed: u32,
    /// Those that do not fit into memory.
    pub left_out: u32,
    /// Those for which the file has no data in some places. Its fill value stands there.
    pub absent: u32,
    /// Whether some samples in those that have arrived have no value.
    pub gaps: bool,
    /// Whether there is something of it to show everywhere, be it coarser than wanted.
    pub covered: bool,
    /// The smallest and the largest physical value in those that have arrived, and in the
    /// coarser ones that stand in for the others. They reach a little beyond the picture.
    pub range: Option<[f64; 2]>,
}

/// The longest scale bar, in logical pixels, and as a part of the viewport.
const SCALE_BAR: (f64, f64) = (160.0, 0.2);

/// Describes a viewport after the plan has claimed its bricks.
pub(crate) fn describe(
    scene: &Scene<'_>,
    eye: Eye,
    atlas: &Atlas,
    loader: &Loader,
    blocks: Blocks<'_>,
) -> ViewportReport {
    let info = scene.subject.info;
    let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    let left_out = u32::try_from(scene.choice.left_out).unwrap_or(u32::MAX);
    let wanted = scene.choice.levels.first();
    // There is something to see, but not even a part of it can be shown.
    let is_too_large = wanted.is_none() && scene.choice.is_limited();

    let perspective = match &eye.camera {
        Camera::Plane(_) => None,
        Camera::Volume(camera) => camera.perspective(),
    };

    let is_coming = |id: BrickId| atlas.awaits(&id) && !blocks.is_lost(loader, id);
    let mut channels = Vec::new();
    let mut waiting = false;
    for channel in &scene.subject.view.channels {
        let mut report = ChannelReport { channel: channel.channel, ..ChannelReport::default() };
        let mut codes: Option<(f64, f64)> = None;
        let mut add = |range: Option<(f64, f64)>| {
            let both = codes.into_iter().chain(range);
            codes = both.reduce(|(low, high), (l, h)| (low.min(l), high.max(h)));
        };
        let mut covered = wanted.is_none() && !is_too_large;
        if let Some(seen) = wanted {
            report.wanted = count(seen.bricks.len()).saturating_add(left_out);
            report.left_out = left_out;
            for id in scene.ids(seen, channel.channel) {
                if let Some(brick) = atlas.get(&id) {
                    report.absent += u32::from(brick.stats.absent);
                    report.gaps |= brick.stats.has_missing;
                    add(brick.stats.range);
                } else if blocks.is_lost(loader, id) {
                    report.failed += 1;
                } else if atlas.awaits(&id) || seen.sparse.is_some() {
                    report.pending += 1;
                } else {
                    report.left_out += 1;
                }
            }
            covered = report.pending + report.failed + report.left_out == 0;
            if !covered {
                // If no other level is complete, all that is there stands in for the rest.
                let stand_in = scene.stand_in(channel.channel, |id| atlas.get(id).is_some());
                covered = stand_in.is_some();
                let coarser = scene.choice.levels.iter().skip(1);
                coarser
                    .filter(|other| stand_in.is_none_or(|level| level.level == other.level))
                    .flat_map(|seen| scene.ids(seen, channel.channel))
                    .filter_map(|id| atlas.get(&id))
                    .for_each(|brick| add(brick.stats.range));
            }
        }
        report.range = codes.and_then(|codes| physical(info, channel.channel, codes));
        report.covered = covered;
        let mut levels = scene.choice.levels.iter();
        waiting |= levels.any(|seen| scene.ids(seen, channel.channel).any(is_coming));
        channels.push(report);
    }
    // Without the sample of a finer level nobody knows whether that is all.
    let mut sample = scene.choice.sample.iter().flat_map(|seen| scene.every_id(seen));
    let is_open = sample.any(is_coming);
    waiting |= is_open;
    let mut missing =
        is_open || is_too_large || channels.iter().any(|c| c.pending + c.failed + c.left_out > 0);
    let mut has_hole = channels.iter().any(|channel| !channel.covered);
    if scene.subject.view.channels.iter().any(|channel| channel.window.is_none()) {
        // It is not drawn before its window is known.
        (missing, waiting, has_hole) = (true, true, true);
    }
    let state = match (missing, waiting) {
        (false, _) => State::Complete,
        (true, false) => State::Incomplete,
        (true, true) if has_hole => State::Loading,
        (true, true) => State::Preview,
    };

    let level = wanted.map_or(0, |seen| seen.level);
    let geometry = scene.geometry(level);
    let scale = scale_of(&eye.camera);
    let ratio = scene.subject.stage.pixel_ratio;
    let native = scene.normal().map_or(info.space.finest_spacing() * ratio, |normal| {
        PlaneCamera::native_scale(normal, &info.space, ratio)
    });
    let longest = SCALE_BAR.0.min(scene.viewport.width * SCALE_BAR.1);
    ViewportReport {
        id: scene.viewport.id,
        state,
        exact: false,
        camera: eye.camera,
        fitted: eye.fitted,
        from: match &eye.camera {
            Camera::Volume(camera) => camera.viewpoint(info.space.frame),
            Camera::Plane(_) => None,
        },
        zoom: native / scale,
        scale_bar: match perspective {
            None => ScaleBar::new(scale, info.length_unit(), longest),
            Some(_) => None,
        },
        detail: DetailReport {
            level,
            factor: geometry.scale.to_array(),
            reduction: info.levels.get(level as usize).map_or(Reduction::Unknown, |l| l.reduction),
            limited: scene.choice.is_limited() || channels.iter().any(|c| c.left_out > 0),
            saving: scene.saving,
            keeps_pace: scene.keeps_pace,
        },
        plane: match &*scene.sight {
            Sight::Plane(sight) => Some(PlaneReport {
                frame: on_canvas(&sight.frame, scene.rect.min, ratio),
                slices: sight.base_slices(&geometry).unwrap_or_default(),
                edges: info.space.edges(sight.layout),
                from_volume: scene.is_from_volume(),
            }),
            Sight::Volume(_) => None,
        },
        channels,
    }
}

/// A frame that counts device pixels from the corner of a viewport, for logical pixels of the
/// canvas. `corner` is where the viewport begins, in device pixels.
fn on_canvas(frame: &PlaneFrame, corner: UVec2, pixel_ratio: f64) -> PlaneFrame {
    PlaneFrame {
        origin: frame.at(-corner.as_dvec2()),
        du: frame.du * pixel_ratio,
        dv: frame.dv * pixel_ratio,
    }
}

/// Two codes of a channel as physical values, the smaller one first.
fn physical(info: &SourceInfo, channel: u32, (low, high): (f64, f64)) -> Option<[f64; 2]> {
    let scale = info.channels.get(channel as usize)?.scale;
    let (a, b) = (scale.physical(low)?, scale.physical(high)?);
    Some([a.min(b), a.max(b)])
}
