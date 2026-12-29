//! The complete, serialisable description of what is on screen.
//!
//! It has three parts.
//!
//! * The [`View`] is what the scientist chose: time, position, channels and modes. It
//!   holds no pixels and no theme, so a stored one looks right on every screen.
//! * The [`Stage`] is where that is drawn: the canvas, its viewports and the colours
//!   around the data.
//! * The [`Camera`] of each viewport says which part is in sight. The engine owns it,
//!   because a gesture must not wait for the host, and tells the host about every change.
//!
//! The host owns the first two. A source with all three gives the same picture every time,
//! so the host can hand them to a new engine after a lost GPU device or a crash.

use glam::{DVec2, DVec3, UVec2, UVec3};
use serde::{Deserialize, Serialize};

use crate::{
    camera::{Extent, PlaneCamera, Viewpoint, VolumeCamera},
    color::{CHANNEL_COLORS, ColorMap, PURE_COLORS, Rgb},
    geometry::{Axis, Convention, SpaceFrame},
    names,
    source::{ChannelInfo, Semantics, SourceInfo},
    tone::{Tone, ValueScale, Window},
    voxel::VoxelType,
};

/// How a channel is coloured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChannelColor {
    /// Black to one colour, in proportion to the brightness.
    Solid(Rgb),
    /// A colour map.
    Map(ColorMap),
}

impl ChannelColor {
    /// The colour of a brightness from 0 to 1. Components 0..1.
    #[must_use]
    pub fn at(self, n: f64) -> [f64; 3] {
        match self {
            Self::Solid(color) => color.unit().map(|component| n.clamp(0.0, 1.0) * component),
            Self::Map(map) => map.at(n),
        }
    }
}

/// One visible channel.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ChannelView {
    /// The channel, counted from 0 as the source stores them.
    pub channel: u32,
    /// Display window in physical units. Without one the channel is loaded, but not drawn: the
    /// first picture of it must not be one with a made-up window.
    pub window: Option<Window>,
    /// Display gamma; 1 leaves the ramp straight.
    #[serde(default = "one")]
    pub gamma: f64,
    /// Swap dark and bright.
    #[serde(default)]
    pub invert: bool,
    /// Colour.
    pub color: ChannelColor,
    /// Whether slices mark what is darker or brighter than the window.
    #[serde(default)]
    pub marks: bool,
}

const fn one() -> f64 {
    1.0
}

impl ChannelView {
    /// How every channel is shown at first: in the file's colour and window.
    ///
    /// One without a colour gets that of its [name](crate::names), or else the next one of
    /// [`CHANNEL_COLORS`] that is not near to a colour which another channel has from its name or
    /// from the file. A channel that is alone is grey.
    ///
    /// One without a window has none yet, and the host asks the reader for it. The whole range
    /// serves where no window can be chosen, for a video, which was made for a screen, and for three
    /// channels that look like a colour picture: with a window for each, what is grey would not be
    /// grey.
    #[must_use]
    pub fn first_of_each(source: &SourceInfo) -> Vec<Self> {
        let is_alone = source.channels.len() == 1;
        let is_picture = is_color_picture(source);
        let is_whole = !source.has_windows()
            || source.is_film
            || (is_picture && source.semantics == Semantics::Intensity);
        let named = names::colors_of(&source.channels);
        let own = |(info, named): (&ChannelInfo, &Option<Rgb>)| info.color.or(*named);
        let taken: Vec<Rgb> = source.channels.iter().zip(&named).filter_map(own).collect();
        let is_free = |new: &Rgb| !taken.iter().any(|old| new.is_near(*old));
        let free = CHANNEL_COLORS.into_iter().filter(is_free);
        let mut pure = PURE_COLORS.into_iter().filter(|_| is_picture);
        let mut palette = free.chain(CHANNEL_COLORS.into_iter().cycle());
        let look = |((channel, info), named): ((u32, &ChannelInfo), Option<Rgb>)| {
            let pure = pure.next();
            let given = || pure.or(named).or_else(|| palette.next());
            let color = if is_alone { info.color } else { info.color.or_else(given) };
            Self {
                channel,
                window: info.window.or_else(|| is_whole.then(|| source.whole_range(channel))),
                gamma: 1.0,
                invert: info.invert,
                color: color.map_or(ChannelColor::Map(ColorMap::Gray), ChannelColor::Solid),
                marks: false,
            }
        };
        (0..).zip(&source.channels).zip(named).map(look).collect()
    }

    /// The same for one channel. One that the source does not have is grey and has no window.
    #[must_use]
    pub fn first(source: &SourceInfo, channel: u32) -> Self {
        let color = ChannelColor::Map(ColorMap::Gray);
        let unknown =
            Self { channel, window: None, gamma: 1.0, invert: false, color, marks: false };
        Self::first_of_each(source).get(channel as usize).copied().unwrap_or(unknown)
    }

    /// How the channel's codes become brightness, once the window is known. A window that runs
    /// backwards is put in order, and dark and bright change places. Renderers therefore never
    /// see one.
    #[must_use]
    pub fn tone(&self, scale: ValueScale) -> Option<Tone> {
        let Window { low, high } = self.window?;
        Some(Tone {
            window: scale.code_window(Window::new(low, high)),
            gamma: self.gamma,
            invert: self.invert != (low > high),
        })
    }
}

/// How visible channels are combined.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mixing {
    /// Add the colours and limit the sum, as light adds.
    #[default]
    Add,
    /// Keep the largest of each colour component.
    Maximum,
}

/// How data is read between the centres of its samples. Labels are never linear.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Interpolation {
    /// Every sample is a flat box.
    Nearest,
    /// Linear between sample centres.
    #[default]
    Linear,
}

/// How values along the line of sight become one value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Projection {
    /// The largest value.
    #[default]
    Maximum,
    /// The smallest value.
    Minimum,
    /// The average.
    Mean,
}

/// Several slices shown as one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct Slab {
    /// Level-0 slices across x, y and z, centred on the focus. 1 is a single slice.
    pub slices: UVec3,
    /// How they are combined.
    pub projection: Projection,
}

impl Slab {
    /// As many slices in every direction.
    #[must_use]
    pub const fn of(slices: u32, projection: Projection) -> Self {
        Self { slices: UVec3::splat(slices), projection }
    }
}

impl Default for Slab {
    fn default() -> Self {
        Self::of(1, Projection::Maximum)
    }
}

/// How the volume view draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VolumeMode {
    /// The brightest value along each ray. Unlit.
    #[default]
    Maximum,
    /// The average value along each ray. Unlit.
    Mean,
    /// Semi-transparent matter. Brighter values are more opaque.
    Composite,
    /// The first surface at a chosen brightness.
    Surface,
}

impl VolumeMode {
    /// Those that can show a source, the likely ones first. Labels are drawn in one way only.
    #[must_use]
    pub const fn of(source: &SourceInfo) -> &'static [Self] {
        match source.semantics {
            Semantics::Intensity => &[Self::Maximum, Self::Composite, Self::Surface, Self::Mean],
            // Matter has the colour of the sample itself. The largest red, green and blue
            // along a ray are from different places, and together no colour of anything.
            Semantics::Rgb => &[Self::Mean, Self::Composite],
            Semantics::Labels => &[],
        }
    }
}

/// Which resolution level a picture at rest is drawn from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Detail {
    /// The coarsest one that is as fine as the screen.
    #[default]
    Screen,
    /// The finest one that fits into memory. Slower. For finding the largest value, which
    /// levels made by averaging do not have.
    Full,
}

/// Settings of the volume view.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct VolumeStyle {
    /// How rays are evaluated.
    pub mode: VolumeMode,
    /// Opacity of the brightest value over one finest sample distance is
    /// `1 - exp(-density)`. Used by [`VolumeMode::Composite`].
    pub density: f64,
    /// Brightness below which matter is invisible, from 0 to 1 in the display
    /// window. Used by [`VolumeMode::Composite`].
    pub floor: f64,
    /// Brightness of the surface, from 0 to 1 in the display window. Used by
    /// [`VolumeMode::Surface`].
    pub surface: f64,
    /// Strength of the light, from 0 (flat) to 1. Never applies to
    /// [`VolumeMode::Maximum`] and [`VolumeMode::Mean`], whose colours are data.
    pub lighting: f64,
    /// The visible part of the volume, from 0 to 1 along x, y and z.
    pub clip: [[f64; 2]; 3],
    /// Whether a cut through the data shows the slice it exposes. Used by
    /// [`VolumeMode::Composite`]; a cut surface always shows it.
    pub cut_faces: bool,
    /// Which resolution level is drawn at rest.
    pub detail: Detail,
    /// How the volume is read between the centres of its samples.
    pub interpolation: Interpolation,
}

impl Default for VolumeStyle {
    fn default() -> Self {
        Self {
            mode: VolumeMode::Maximum,
            density: 0.1,
            floor: 0.08,
            surface: 0.5,
            lighting: 0.6,
            clip: [[0.0, 1.0]; 3],
            cut_faces: true,
            detail: Detail::Screen,
            interpolation: Interpolation::Linear,
        }
    }
}

impl VolumeStyle {
    /// Every number limited to its range. One that is not a number becomes the lower end.
    #[must_use]
    pub fn limited(self) -> Self {
        let limit = |value: f64, low: f64, high: f64| {
            if value.is_nan() { low } else { value.clamp(low, high) }
        };
        Self {
            density: limit(self.density, 0.0, 1e3),
            floor: limit(self.floor, 0.0, 0.999),
            surface: limit(self.surface, 0.0, 1.0),
            lighting: limit(self.lighting, 0.0, 1.0),
            clip: self.clip.map(|range| range.map(|end| limit(end, 0.0, 1.0))),
            ..self
        }
    }
}

/// What a viewport looks at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Look {
    /// The slice across x.
    X,
    /// The slice across y.
    Y,
    /// The slice across z.
    Z,
    /// The whole volume.
    Volume,
}

impl Look {
    /// The axis across the slice, or `None` for the volume.
    #[must_use]
    pub const fn normal(self) -> Option<Axis> {
        match self {
            Self::X => Some(Axis::X),
            Self::Y => Some(Axis::Y),
            Self::Z => Some(Axis::Z),
            Self::Volume => None,
        }
    }
}

/// How a viewport looks at it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", tag = "kind")]
pub enum Camera {
    /// At one slice.
    Plane(PlaneCamera),
    /// At the whole volume.
    Volume(VolumeCamera),
}

/// A rectangle of the canvas.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Viewport {
    /// Chosen by the host, stable while the viewport is the same one.
    pub id: u32,
    /// What it looks at.
    pub look: Look,
    /// Left edge in logical pixels.
    pub x: f64,
    /// Top edge in logical pixels.
    pub y: f64,
    /// Width in logical pixels.
    pub width: f64,
    /// Height in logical pixels.
    pub height: f64,
    /// Colour behind and around the data.
    pub background: Rgb,
}

impl Viewport {
    /// The size for camera calculations.
    #[must_use]
    pub fn extent(&self, pixel_ratio: f64) -> Extent {
        Extent { logical: DVec2::new(self.width, self.height), pixel_ratio }
    }

    /// The position of a canvas point, measured from the middle of the viewport.
    #[must_use]
    pub fn from_middle(&self, canvas: DVec2) -> DVec2 {
        canvas - DVec2::new(self.x + self.width / 2.0, self.y + self.height / 2.0)
    }
}

/// Where a view is drawn.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Stage {
    /// The canvas in device pixels.
    pub size: UVec2,
    /// Device pixels per logical pixel.
    pub pixel_ratio: f64,
    /// Colour between the viewports.
    pub background: Rgb,
    /// Colour in slices where there is no value: data that has not arrived yet, and samples
    /// without one.
    pub pending: Rgb,
    /// Colour of the lines that show where slices are. They get a dark edge, so that they can
    /// be seen over bright data too.
    pub lines: Rgb,
    /// The viewports. They do not overlap. At most [`Stage::MAX_VIEWPORTS`].
    pub viewports: Vec<Viewport>,
}

impl Stage {
    /// The most viewports.
    pub const MAX_VIEWPORTS: usize = 8;

    /// The viewport with this id.
    #[must_use]
    pub fn viewport(&self, id: u32) -> Option<&Viewport> {
        self.viewports.iter().find(|v| v.id == id)
    }
}

/// What a host goes through step by step. The last step is followed by the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Playing {
    /// The slices across x.
    X,
    /// The slices across y.
    Y,
    /// The slices across z.
    Z,
    /// The time points.
    Time,
}

impl Playing {
    /// The axis across the slices, or `None` for time.
    #[must_use]
    pub const fn normal(self) -> Option<Axis> {
        match self {
            Self::X => Some(Axis::X),
            Self::Y => Some(Axis::Y),
            Self::Z => Some(Axis::Z),
            Self::Time => None,
        }
    }
}

/// What is shown and how, wherever it is drawn.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct View {
    /// Time point.
    pub time: u32,
    /// The point all slices pass through, in level-0 index coordinates.
    pub focus: DVec3,
    /// The visible channels, drawn in this order. At most [`View::MAX_CHANNELS`].
    pub channels: Vec<ChannelView>,
    /// How channels are combined.
    #[serde(default)]
    pub mixing: Mixing,
    /// How samples are read between their centres.
    #[serde(default)]
    pub interpolation: Interpolation,
    /// How slices of patient data are turned.
    #[serde(default)]
    pub convention: Convention,
    /// Slab thickness for slice views.
    #[serde(default)]
    pub slab: Slab,
    /// How fine slices beside other pictures are. With [`Detail::Screen`] a phone may show them
    /// coarser than the screen is, to load less. With [`Detail::Full`] they are as fine as alone.
    #[serde(default)]
    pub slice_detail: Detail,
    /// Volume view settings.
    #[serde(default)]
    pub volume: VolumeStyle,
    /// Whether every viewport shows where the slices in the others are.
    #[serde(default)]
    pub crosshair: bool,
    /// Whether the host goes on by itself, and along what. It waits for each step, so the picture
    /// before stays for as long as that takes. This changes no pixel.
    #[serde(default)]
    pub playing: Option<Playing>,
    /// How long each of these steps is meant to stay on screen, in milliseconds. What plays may then
    /// be coarser than the screen, so that it comes in time. Without it, each step takes as long as
    /// all its details need.
    #[serde(default)]
    pub step_ms: Option<f64>,
}

/// Something a view asks for that the source does not have.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum Ignored {
    /// There is no such time point. The last one is shown.
    Time,
    /// The position is outside the data. The nearest one inside is shown.
    Focus,
    /// There is no such channel.
    UnknownChannel {
        /// The number in the view.
        channel: u32,
    },
    /// The channel is in the list twice. The first entry counts.
    RepeatedChannel {
        /// The number in the view.
        channel: u32,
    },
    /// More channels than can be drawn at once.
    SurplusChannel {
        /// The number in the view.
        channel: u32,
    },
}

impl View {
    /// The most channels that can be visible at once.
    pub const MAX_CHANNELS: usize = 8;
    /// Channels shown at first when the file does not choose.
    const FIRST_CHANNELS: usize = 3;

    /// The view a source is first shown with.
    ///
    /// The body of a patient is solid matter, and so is everything in colour, because its largest
    /// red, green and blue are not one colour. Everywhere else the brightest value comes first.
    #[must_use]
    pub fn first(source: &SourceInfo) -> Self {
        let mode = match (source.semantics, source.space.frame) {
            (Semantics::Rgb, _) | (_, SpaceFrame::Patient) => VolumeMode::Composite,
            (_, SpaceFrame::Image) => VolumeMode::Maximum,
        };
        Self {
            time: source.initial_time,
            focus: source.initial_index.as_dvec3(),
            channels: Self::first_channels(source),
            mixing: Mixing::Add,
            interpolation: Interpolation::Linear,
            convention: Convention::default(),
            slab: Slab::default(),
            slice_detail: Detail::Screen,
            volume: VolumeStyle { mode, ..VolumeStyle::default() },
            crosshair: true,
            playing: None,
            step_ms: None,
        }
    }

    /// The channels that the file marks as active, or else the first three.
    ///
    /// Light that went through the sample is not one of these three, because it would hide the
    /// others. If there is nothing else, one picture of it is enough: two of them are only
    /// brighter. In a photograph red, green and blue belong together, whatever the file marks.
    fn first_channels(source: &SourceInfo) -> Vec<ChannelView> {
        let looks = ChannelView::first_of_each(source);
        let lights = names::are_transmitted(&source.channels);
        let first = |most: usize, is_wanted: &dyn Fn(&ChannelInfo, bool) -> bool| {
            let all = looks.iter().zip(&source.channels).zip(&lights);
            let wanted = all.filter(|((_, info), is_light)| is_wanted(info, **is_light));
            wanted.map(|((look, _), _)| *look).take(most).collect::<Vec<_>>()
        };
        let is_photograph = source.semantics == Semantics::Rgb;
        // Three pictures of light in red, green and blue are one in colour.
        let have_colors = source.channels.iter().all(|info| info.color.is_some());
        let is_picture = is_color_picture(source)
            || (have_colors && names::are_red_green_and_blue(&source.channels));
        let has_light = source.semantics == Semantics::Intensity && !is_picture;
        [
            first(Self::MAX_CHANNELS, &|info, _| info.active == Some(true) && !is_photograph),
            first(Self::FIRST_CHANNELS, &|_, is_light| !(has_light && is_light)),
            first(1, &|_, _| true),
        ]
        .into_iter()
        .find(|channels| !channels.is_empty())
        .unwrap_or_default()
    }

    /// The view as it is drawn for a source, and what was left out of it.
    ///
    /// Everything `docs/picture.md` says about sources that cannot show every setting is
    /// applied here, so that planner and renderers need no rule for it: labels are one
    /// channel and one slice, colour pictures are red, green and blue.
    #[must_use]
    pub fn for_source(&self, source: &SourceInfo) -> (Self, Vec<Ignored>) {
        let mut view = self.clone();
        let mut ignored = Vec::new();

        let last = source.times.saturating_sub(1);
        if view.time > last {
            view.time = last;
            ignored.push(Ignored::Time);
        }
        let (low, high) = (DVec3::splat(-0.5), source.size().as_dvec3() - 0.5);
        if !(view.focus.cmpge(low) & view.focus.cmple(high)).all() {
            // `max` and `min` take the other number when one is not a number.
            view.focus = view.focus.max(low).min(high.max(low));
            ignored.push(Ignored::Focus);
        }

        let mut channels: Vec<ChannelView> = Vec::new();
        for wanted in &self.channels {
            let channel = wanted.channel;
            if channel as usize >= source.channels.len() {
                ignored.push(Ignored::UnknownChannel { channel });
            } else if channels.iter().any(|c| c.channel == channel) {
                ignored.push(Ignored::RepeatedChannel { channel });
            } else if channels.len() >= Self::MAX_CHANNELS {
                ignored.push(Ignored::SurplusChannel { channel });
            } else {
                channels.push(*wanted);
            }
        }
        view.channels = channels;
        view.slab.slices = view.slab.slices.max(UVec3::ONE);
        view.step_ms = view.step_ms.filter(|ms| ms.is_finite() && *ms > 0.0);
        view.volume = view.volume.limited();

        match source.semantics {
            Semantics::Intensity => {}
            Semantics::Labels => {
                view.channels.truncate(1);
                for channel in &mut view.channels {
                    // Labels have no contrast, so there is none to wait for.
                    channel.window.get_or_insert(Window::new(0.0, 1.0));
                }
                view.interpolation = Interpolation::Nearest;
                view.volume.interpolation = Interpolation::Nearest;
                view.slab = Slab::default();
            }
            Semantics::Rgb => {
                view.channels = pure_colors(source, &view.channels);
                view.mixing = Mixing::Add;
                view.slab.projection = Projection::Mean;
                if !VolumeMode::of(source).contains(&view.volume.mode) {
                    view.volume.mode = VolumeMode::Mean;
                }
            }
        }
        (view, ignored)
    }
}

/// Whether the channels are red, green and blue. Many programs store a colour picture as three
/// channels of 8 bits, without a word about it.
fn is_color_picture(source: &SourceInfo) -> bool {
    match source.semantics {
        Semantics::Rgb => true,
        Semantics::Intensity => {
            source.voxel == VoxelType::U8
                && source.channels.iter().all(|info| info.color.is_none())
                && names::are_red_green_and_blue(&source.channels)
        }
        Semantics::Labels => false,
    }
}

/// Red, green and blue in one window.
fn pure_colors(source: &SourceInfo, wanted: &[ChannelView]) -> Vec<ChannelView> {
    let window = common_window(source, wanted);
    let marks = wanted.iter().any(|view| view.marks);
    (0_u32..)
        .zip(PURE_COLORS)
        .take(source.channels.len())
        .map(|(channel, color)| ChannelView {
            channel,
            window,
            gamma: 1.0,
            invert: false,
            color: ChannelColor::Solid(color),
            marks,
        })
        .collect()
}

/// With a window for each of its three colours, what is grey in a picture would not be grey on
/// the screen. So they share the smallest one that holds all three. It is known once these are.
fn common_window(source: &SourceInfo, wanted: &[ChannelView]) -> Option<Window> {
    let colors = wanted.iter().filter(|view| (view.channel as usize) < PURE_COLORS.len());
    let mut windows = colors.map(|view| view.window);
    let Some(first) = windows.next().filter(|_| source.has_windows()) else {
        return Some(source.whole_range(0));
    };
    windows.fold(first, |common, window| {
        let (common, window) = (common?, window?);
        Some(Window::new(common.low.min(window.low), common.high.max(window.high)))
    })
}

/// A camera movement. The host turns pointer, wheel and key events into these; the
/// engine applies them without waiting for the interface.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", tag = "kind")]
pub enum Gesture {
    /// Drag the picture. Logical pixels.
    Pan {
        /// To the right.
        dx: f64,
        /// Down.
        dy: f64,
    },
    /// Enlarge around a canvas point.
    Zoom {
        /// Above 1 enlarges.
        factor: f64,
        /// Canvas x of the fixed point.
        x: f64,
        /// Canvas y of the fixed point.
        y: f64,
    },
    /// Turn the volume. Logical pixels of drag.
    Orbit {
        /// To the right.
        dx: f64,
        /// Down.
        dy: f64,
    },
    /// Show everything. A volume keeps the angle from which it is seen.
    Fit,
    /// Look from a standard viewpoint. Volumes only.
    Look {
        /// Where from.
        from: Viewpoint,
    },
    /// Make what is near larger than what is far, or stop doing so. Volumes only.
    #[serde(rename_all = "camelCase")]
    Perspective {
        /// Vertical field of view in degrees, from 1 to 120. Everything else is a parallel view.
        field_of_view: Option<f64>,
    },
    /// Use this camera, for example the one from before the engine was started again. The
    /// viewport need not be on the stage.
    Place {
        /// The camera.
        camera: Camera,
        /// Whether it is to show everything, and to follow the size of the viewport.
        fitted: bool,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        geometry::{LevelGeometry, Space},
        source::{ChunkShape, Level, Reduction, Registration},
    };

    #[test]
    fn a_view_reads_from_the_json_the_host_writes() {
        let text = r##"{
            "time": 3,
            "focus": [10, 20, 5],
            "channels": [
                {"channel": 0, "window": {"low": 0, "high": 4095}, "color": {"solid": "#00ff66"}},
                {"channel": 2, "window": {"low": 5, "high": 9}, "gamma": 1.5, "invert": true, "color": {"map": "magma"}}
            ],
            "volume": {"mode": "surface"}
        }"##;
        let view: View = serde_json::from_str(text).unwrap();
        assert_eq!(view.focus, DVec3::new(10.0, 20.0, 5.0));
        assert_eq!(view.slab.slices, UVec3::ONE);
        assert!((view.channels[0].gamma - 1.0).abs() < f64::EPSILON);
        let expected = VolumeStyle { mode: VolumeMode::Surface, ..VolumeStyle::default() };
        assert_eq!(view.volume, expected);
        let again: View = serde_json::from_str(&serde_json::to_string(&view).unwrap()).unwrap();
        assert_eq!(again, view);
    }

    #[test]
    fn a_window_that_runs_backwards_swaps_dark_and_bright() {
        let mut channel = ChannelView {
            channel: 0,
            window: Some(Window { low: 30.0, high: 10.0 }),
            gamma: 2.0,
            invert: false,
            color: ChannelColor::Map(ColorMap::Gray),
            marks: false,
        };
        let backwards = channel.tone(ValueScale::IDENTITY).unwrap();
        assert!((backwards.apply(10.0) - 1.0).abs() < 1e-12);
        assert!(backwards.apply(30.0).abs() < 1e-12);
        // The same as the window in order, inverted.
        channel.window = Some(Window::new(10.0, 30.0));
        channel.invert = true;
        assert_eq!(channel.tone(ValueScale::IDENTITY), Some(backwards));
        channel.window = Some(Window { low: 30.0, high: 10.0 });
        assert!(!channel.tone(ValueScale::IDENTITY).unwrap().invert, "twice is not at all");
        channel.window = None;
        assert_eq!(channel.tone(ValueScale::IDENTITY), None);
    }

    #[test]
    fn a_stage_reads_from_the_json_the_host_writes() {
        let text = r##"{
            "size": [2400, 1200], "pixelRatio": 2,
            "background": "#ffffff", "pending": "#dddddd", "lines": "#73dfff",
            "viewports": [
                {"id": 1, "look": "z", "x": 0, "y": 0, "width": 800, "height": 600,
                 "background": "#e5e5e5"},
                {"id": 2, "look": "volume", "x": 800, "y": 0, "width": 400, "height": 600,
                 "background": "#08090b"}
            ]
        }"##;
        let stage: Stage = serde_json::from_str(text).unwrap();
        assert_eq!(stage.viewport(2).unwrap().look, Look::Volume);
        assert_eq!(stage.viewport(1).unwrap().extent(2.0).device(), DVec2::new(1600.0, 1200.0));
    }

    #[test]
    fn a_misspelt_setting_is_an_error() {
        let view = View::first(&source(3, Semantics::Intensity));
        let mut value = serde_json::to_value(&view).unwrap();
        value["slabb"] = 3.into();
        let error = serde_json::from_value::<View>(value).unwrap_err();
        assert!(error.to_string().contains("slabb"), "{error}");
    }

    fn source(channels: usize, semantics: Semantics) -> SourceInfo {
        let geometry = LevelGeometry::base(UVec3::new(100, 80, 10));
        SourceInfo {
            voxel: VoxelType::U8,
            exact: true,
            semantics,
            levels: vec![Level {
                geometry,
                chunk: ChunkShape { x: 64, y: 64, z: 1, c: 1, t: 1 },
                container: None,
                across: [None; 3],
                reduction: Reduction::Unknown,
                computed: false,
            }],
            registration: Registration::Declared,
            channels: vec![ChannelInfo::default(); channels],
            times: 5,
            time_axis: None,
            is_film: false,
            space: Space::default(),
            no_data: None,
            initial_time: 2,
            initial_index: UVec3::new(50, 40, 5),
        }
    }

    #[test]
    fn the_first_view_follows_the_file() {
        let mut file = source(6, Semantics::Intensity);
        assert_eq!(shown_at_first(&file), [0, 1, 2]);
        file.channels[1].active = Some(true);
        file.channels[4].active = Some(true);
        file.channels[4].window = Some(Window::new(3.0, 9.0));
        file.channels[4].color = Some(Rgb([1, 2, 3]));
        assert_eq!(shown_at_first(&file), [1, 4]);
        let view = View::first(&file);
        assert_eq!((view.time, view.focus), (2, DVec3::new(50.0, 40.0, 5.0)));
        assert_eq!(view.channels[0].window, None, "nobody knows a good one yet");
        assert_eq!(view.channels[1].window, Some(Window::new(3.0, 9.0)));
        assert_eq!(view.channels[1].color, ChannelColor::Solid(Rgb([1, 2, 3])));
        assert_eq!(view.for_source(&file), (view, Vec::new()));

        let mut single = source(1, Semantics::Intensity);
        assert_eq!(View::first(&single).channels[0].color, ChannelColor::Map(ColorMap::Gray));
        assert_eq!(View::first(&single).volume.mode, VolumeMode::Maximum);
        single.space.frame = SpaceFrame::Patient;
        assert_eq!(View::first(&single).volume.mode, VolumeMode::Composite);
        assert!(!View::first(&single).channels[0].invert);
        single.channels[0].invert = true;
        assert!(View::first(&single).channels[0].invert, "0 is white in the file");
    }

    /// Channels with these names, or without one where a name is empty.
    fn named(names: &str) -> SourceInfo {
        let mut file = source(names.split('|').count(), Semantics::Intensity);
        for (channel, name) in file.channels.iter_mut().zip(names.split('|')) {
            channel.name = Some(name.to_owned()).filter(|name| !name.is_empty());
        }
        file
    }

    /// The colours in which all channels are shown at first.
    fn colors(file: &SourceInfo) -> Vec<Rgb> {
        let solid = |view: ChannelView| match view.color {
            ChannelColor::Solid(color) => color,
            ChannelColor::Map(map) => panic!("{map:?}"),
        };
        ChannelView::first_of_each(file).into_iter().map(solid).collect()
    }

    fn shown_at_first(file: &SourceInfo) -> Vec<u32> {
        View::first(file).channels.iter().map(|view| view.channel).collect()
    }

    #[test]
    fn three_channels_of_8_bits_without_colours_are_a_colour_picture() {
        let whole = Some(Window::new(0.0, 255.0));
        let windows = |file: &SourceInfo| {
            ChannelView::first_of_each(file).iter().map(|view| view.window).collect::<Vec<_>>()
        };
        for names in ["||", "Channel 0|Channel 1|Channel 2", "Red|Green|Blue", "BF|BF|BF"] {
            assert_eq!(colors(&named(names)), PURE_COLORS, "{names}");
            assert_eq!(windows(&named(names)), [whole; 3], "{names}");
        }
        // Stains, a colour in the file, or more bits: they are channels of a microscope.
        let stains = named("DAPI|GFP|TRITC");
        let mut colored = named("||");
        colored.channels[2].color = Some(CHANNEL_COLORS[2]);
        let mut deep = named("||");
        deep.voxel = VoxelType::U16;
        for file in [stains, colored, deep] {
            assert_eq!(colors(&file), CHANNEL_COLORS[..3], "{file:?}");
            assert_eq!(windows(&file), [None; 3], "{file:?}");
        }
        // They are also if somebody chose these very colours for them.
        let mut chosen = named("||");
        for (channel, color) in chosen.channels.iter_mut().zip(PURE_COLORS) {
            channel.color = Some(color);
        }
        assert_eq!(windows(&chosen), [None; 3]);
    }

    #[test]
    fn a_channel_is_shown_in_the_colour_that_it_is_named_after() {
        let ([red, green, blue], white) = (PURE_COLORS, Rgb::WHITE);
        let [first, second, third, fourth, ..] = CHANNEL_COLORS;
        assert_eq!(colors(&named("Gray|Green|red")), [white, green, red]);
        // The colours of the palette go to those that need one, the best one first.
        let mixed = named("Bright|DAPI|Cy5|GFP|TL DIC|");
        assert_eq!(colors(&mixed), [white, first, second, third, white, fourth]);
        // If several are called so, it is not the name of any.
        assert_eq!(colors(&named("Gray|Gray")), [first, second]);
        assert_eq!(colors(&named("Gray|Gray|Green")), [first, third, green]);
        // Unless they are taken for light.
        assert_eq!(colors(&named("Gray|Green|Gray|Red")), [white, green, white, red]);
        let stains = "Gray--FLUO--DAPI|Gray--FLUO--GFP|Gray--TL-BF--EMP_BF|Red--FLUO--Y3";
        assert_eq!(colors(&named(stains)), [first, second, white, red]);
        let one = "Gray--FLUO--CY5|Green--FLUO--GFP|Gray--TL-BF--EMP_BF";
        assert_eq!(colors(&named(one)), [white, green, white]);
        // These are red, green and blue whatever their samples are like. Numbers and one name for
        // all say so only of 8 bits.
        for (names, expected) in [
            ("R|G|B", PURE_COLORS),
            ("Red channel|Green channel|Blue channel", PURE_COLORS),
            ("Red|g|Channel B", PURE_COLORS),
            ("Channel 0|Channel 1|Channel 2", [first, second, third]),
            ("BF|BF|BF", [white; 3]),
        ] {
            let mut deep = named(names);
            deep.voxel = VoxelType::U16;
            assert_eq!(colors(&deep), expected, "{names}");
        }
        // Letters are colours if all three are there, and none of them twice.
        assert_eq!(colors(&named("R|G|B|NIR")), [red, green, blue, fourth]);
        assert_eq!(colors(&named("DAPI|B|G|R"))[1..], [blue, green, red]);
        assert_eq!(colors(&named("R|G")), [first, second]);
        assert_eq!(colors(&named("R|G|B|R"))[..3], [first, second, third]);
        // The file knows better.
        let mut file = named("Red|Bright|GFP");
        file.channels[0].color = Some(Rgb([1, 2, 3]));
        file.channels[1].color = Some(Rgb([4, 5, 6]));
        assert_eq!(colors(&file), [Rgb([1, 2, 3]), Rgb([4, 5, 6]), first]);
        // One alone needs no colour to be told apart.
        for name in ["Red", "DAPI", ""] {
            let alone = View::first(&named(name)).channels[0].color;
            assert_eq!(alone, ChannelColor::Map(ColorMap::Gray), "{name:?}");
        }
        // There may be more channels than colours.
        let many = source(CHANNEL_COLORS.len() + 1, Semantics::Intensity);
        assert_eq!(colors(&many)[CHANNEL_COLORS.len()], first);
    }

    #[test]
    fn no_channel_gets_a_colour_like_that_of_another() {
        let ([red, green, blue], white) = (PURE_COLORS, Rgb::WHITE);
        let [first, second, third, fourth, ..] = CHANNEL_COLORS;
        for (names, expected) in [
            ("DAPI|Green|Far red", [first, green, third]),
            ("Blue|GFP|mCherry", [blue, second, third]),
            ("DAPI|GFP|Red", [first, second, red]),
            ("Hoechst|Red|Cy5", [first, red, second]),
            ("BF|DAPI|GFP", [white, first, second]),
            ("Green|Red|Blue", [green, red, blue]),
        ] {
            assert_eq!(colors(&named(names)), expected, "{names}");
        }
        assert_eq!(colors(&named("Blue|Green|Red|Far red"))[3], fourth);
        // The same for colours from the file, also from a channel that comes later.
        let mut file = named("DAPI|GFP|mCherry");
        file.channels[2].color = Some(blue);
        assert_eq!(colors(&file), [second, third, blue]);
        // If all colours are near to one in use, they are given away all the same.
        let mut many = named("Red|Green|Blue|Cyan|Magenta|Yellow|a|b|c");
        many.channels[8].color = Some(CHANNEL_COLORS[7]);
        assert_eq!(colors(&many)[6..8], [first, second]);
    }

    #[test]
    fn light_through_the_sample_does_not_cover_the_other_channels_at_first() {
        for (names, shown) in [
            ("Bright|DAPI|GFP|mCherry|Cy5", &[1, 2, 3][..]),
            ("Cy5|BF", &[0]),
            ("Green|T PMT-T1|Red", &[0, 2]),
            ("Cyan|Magenta|Gray", &[0, 1]),
            ("DAPI|GFP|Cy5|BF", &[0, 1, 2]),
            // Without anything else it is what there is to see.
            ("BF|DIC", &[0]),
            ("BF", &[0]),
            // A scan may record it beside each stain.
            ("Gray|Green|Gray|Red", &[1, 3]),
            // This is not known to be light.
            ("Gray|Gray", &[0, 1]),
            ("Gray|Gray|Green", &[0, 1, 2]),
            // Three of 8 bits with one name are a colour picture.
            ("BF|BF|BF", &[0, 1, 2]),
        ] {
            assert_eq!(shown_at_first(&named(names)), shown, "{names}");
        }
        // A colour camera gives three pictures of light with one name.
        for voxel in [VoxelType::U8, VoxelType::U16] {
            let mut camera = named("BF|BF|BF");
            camera.voxel = voxel;
            for (channel, color) in camera.channels.iter_mut().zip(PURE_COLORS) {
                channel.color = Some(color);
            }
            assert_eq!(shown_at_first(&camera), [0, 1, 2], "{voxel:?}");
            // With other names they only have the colours that programs give to any three.
            camera.channels[0].name = Some("DAPI".to_owned());
            assert_eq!(shown_at_first(&camera), [0], "{voxel:?}");
            camera.channels[0].name = Some("DIC".to_owned());
            assert_eq!(shown_at_first(&camera), [0], "{voxel:?}");
        }
        // The file knows better.
        let mut file = named("Cy5|BF");
        file.channels[1].active = Some(true);
        assert_eq!(shown_at_first(&file), [1]);
        file.channels[1].active = Some(false);
        assert_eq!(shown_at_first(&file), [0]);
        // It may mark more than three, but not more than can be drawn.
        let mut file = source(12, Semantics::Intensity);
        for channel in &mut file.channels[2..] {
            channel.active = Some(true);
        }
        assert_eq!(shown_at_first(&file), [2, 3, 4, 5, 6, 7, 8, 9]);
        // The colours of a picture belong together, whatever they are called and marked.
        let mut picture = named("BF|BF|BF");
        picture.semantics = Semantics::Rgb;
        picture.channels[1].active = Some(true);
        assert_eq!(shown_at_first(&picture), [0, 1, 2]);
    }

    #[test]
    fn a_channel_that_does_not_exist_is_grey_and_has_no_window() {
        let file = source(3, Semantics::Labels);
        assert_eq!(ChannelView::first(&file, 2), ChannelView::first_of_each(&file)[2]);
        let missing = ChannelView::first(&file, 3);
        assert_eq!((missing.channel, missing.window), (3, None));
        assert_eq!(missing.color, ChannelColor::Map(ColorMap::Gray));
    }

    #[test]
    fn labels_have_a_window_from_the_beginning() {
        let file = source(1, Semantics::Labels);
        assert_eq!(View::first(&file).channels[0].window, Some(Window::new(0.0, 255.0)));
    }

    #[test]
    fn what_a_source_does_not_have_is_left_out_and_named() {
        let file = source(12, Semantics::Intensity);
        let mut view = View::first(&file);
        let template = view.channels[0];
        let numbers = [3, 40, 3, 0, 1, 2, 4, 5, 6, 7, 8];
        view.channels = numbers.map(|channel| ChannelView { channel, ..template }).to_vec();
        view.time = 9;
        view.focus = DVec3::new(f64::NAN, 1.0, 500.0);
        view.volume.density = f64::NAN;
        view.volume.clip[1] = [-3.0, 7.0];
        let (drawn, ignored) = view.for_source(&file);
        assert_eq!(drawn.channels.len(), View::MAX_CHANNELS);
        assert_eq!((drawn.time, drawn.focus), (4, DVec3::new(-0.5, 1.0, 9.5)));
        assert_eq!((drawn.volume.density, drawn.volume.clip[1]), (0.0, [0.0, 1.0]));
        assert_eq!(
            ignored,
            [
                Ignored::Time,
                Ignored::Focus,
                Ignored::UnknownChannel { channel: 40 },
                Ignored::RepeatedChannel { channel: 3 },
                Ignored::SurplusChannel { channel: 8 },
            ]
        );
    }

    #[test]
    fn labels_are_one_channel_and_one_slice() {
        let file = source(3, Semantics::Labels);
        let mut view = View::first(&file);
        view.slab = Slab::of(9, Projection::Mean);
        let (drawn, _) = view.for_source(&file);
        assert_eq!((drawn.channels.len(), drawn.slab.slices), (1, UVec3::ONE));
        assert_eq!(drawn.interpolation, Interpolation::Nearest);
    }

    #[test]
    fn colour_pictures_are_red_green_and_blue() {
        let file = source(4, Semantics::Rgb);
        let mut view = View::first(&file);
        view.channels.clear();
        view.mixing = Mixing::Maximum;
        let (drawn, _) = view.for_source(&file);
        let colors: Vec<_> = drawn.channels.iter().map(|c| (c.channel, c.color)).collect();
        let solid = |r, g, b| ChannelColor::Solid(Rgb([r, g, b]));
        assert_eq!(colors, [(0, solid(255, 0, 0)), (1, solid(0, 255, 0)), (2, solid(0, 0, 255))]);
        assert_eq!((drawn.mixing, drawn.slab.projection), (Mixing::Add, Projection::Mean));
        assert!(drawn.channels.iter().all(|c| c.window == Some(Window::new(0.0, 255.0))));
    }

    #[test]
    fn a_volume_in_colour_is_matter_or_an_average() {
        use VolumeMode::{Composite, Maximum, Mean, Surface};
        let mut file = source(3, Semantics::Rgb);
        assert_eq!(View::first(&file).volume.mode, Composite);
        let mode = |mode, file: &SourceInfo| {
            let mut view = View::first(file);
            view.volume.mode = mode;
            view.for_source(file).0.volume.mode
        };
        let every = [Maximum, Mean, Composite, Surface];
        assert_eq!(every.map(|chosen| mode(chosen, &file)), [Mean, Mean, Composite, Mean]);
        file.semantics = Semantics::Intensity;
        assert_eq!(every.map(|chosen| mode(chosen, &file)), every);
    }

    #[test]
    fn a_colour_picture_has_two_projections_and_labels_have_none() {
        use VolumeMode::{Composite, Maximum, Mean, Surface};
        let of = |semantics| VolumeMode::of(&source(3, semantics));
        assert_eq!(of(Semantics::Rgb), [Mean, Composite]);
        assert_eq!(of(Semantics::Intensity), [Maximum, Composite, Surface, Mean]);
        assert_eq!(of(Semantics::Labels), []);
    }

    #[test]
    fn the_colours_of_a_picture_share_one_window() {
        let mut file = source(4, Semantics::Rgb);
        let windows = |file: &SourceInfo, chosen: &[(u32, Option<[f64; 2]>)]| {
            let mut view = View::first(file);
            view.channels = chosen
                .iter()
                .map(|&(channel, window)| ChannelView {
                    window: window.map(|[low, high]| Window::new(low, high)),
                    ..ChannelView::first(file, channel)
                })
                .collect();
            let (drawn, _) = view.for_source(file);
            assert_eq!(drawn.channels.len(), 3);
            let window = |view: &ChannelView| view.window.map(|w| [w.low, w.high]);
            let first = window(&drawn.channels[0]);
            assert!(drawn.channels.iter().all(|view| window(view) == first));
            first
        };
        let [red, green, blue] = [[90.0, 3000.0], [40.0, 4000.0], [60.0, 2000.0]].map(Some);
        let all = [(0, red), (1, green), (2, blue), (3, Some([0.0, 60_000.0]))];

        // A photograph is shown as it is.
        file.levels[0].geometry.size.z = 1;
        file.times = 1;
        assert_eq!(windows(&file, &all), Some([0.0, 255.0]));
        assert_eq!(ChannelView::first(&file, 0).window, Some(Window::new(0.0, 255.0)));

        // A video is shown so at first, but whoever wants to see more in the dark can choose.
        let film = SourceInfo { times: 5, is_film: true, ..file.clone() };
        assert_eq!(ChannelView::first(&film, 0).window, Some(Window::new(0.0, 255.0)));
        assert_eq!(windows(&film, &[(0, red), (1, red), (2, red)]), red);

        // A stack, a series and more bits are measurements.
        let mut stack = file.clone();
        stack.levels[0].geometry.size.z = 10;
        let series = SourceInfo { times: 5, ..file.clone() };
        let deep = SourceInfo { voxel: VoxelType::U16, ..file };
        for (file, whole) in [(stack, 255.0), (series, 255.0), (deep, 65_535.0)] {
            // The smallest window that holds all three. The fourth channel is no colour.
            assert_eq!(windows(&file, &all), Some([40.0, 4000.0]));
            assert_eq!(windows(&file, &all[2..]), blue);
            // As long as one is being looked for, there is none.
            assert_eq!(windows(&file, &[(0, red), (1, None), (2, blue)]), None);
            assert!(View::first(&file).channels.iter().all(|view| view.window.is_none()));
            // Who says nothing about the colours gets the whole range.
            assert_eq!(windows(&file, &[]), Some([0.0, whole]));
        }
    }

    #[test]
    fn gestures_read_from_json() {
        let zoom: Gesture =
            serde_json::from_str(r#"{"kind": "zoom", "factor": 1.1, "x": 4, "y": 5}"#).unwrap();
        assert_eq!(zoom, Gesture::Zoom { factor: 1.1, x: 4.0, y: 5.0 });
        assert_eq!(serde_json::from_str::<Gesture>(r#"{"kind": "fit"}"#).unwrap(), Gesture::Fit);
        let text = r#"{"kind": "perspective", "fieldOfView": 30}"#;
        let expected = Gesture::Perspective { field_of_view: Some(30.0) };
        assert_eq!(serde_json::from_str::<Gesture>(text).unwrap(), expected);
    }

    #[test]
    fn cameras_can_be_kept_and_put_back() {
        let text = r#"{"kind": "place", "fitted": false, "camera":
            {"kind": "plane", "normal": "y", "center": [10, 20, 0], "scale": 0.5}}"#;
        let Gesture::Place { camera, fitted: false } = serde_json::from_str(text).unwrap() else {
            panic!("not a placement")
        };
        let expected =
            PlaneCamera { normal: Axis::Y, center: DVec3::new(10.0, 20.0, 0.0), scale: 0.5 };
        assert_eq!(camera, Camera::Plane(expected));
        let volume =
            r#"{"kind": "volume", "orientation": [0, 0, 0, 1], "center": [0, 0, 0], "scale": 1}"#;
        assert!(matches!(serde_json::from_str(volume), Ok(Camera::Volume(_))));
    }

    #[test]
    fn solid_colours_rise_evenly_to_the_full_colour() {
        let color = ChannelColor::Solid(Rgb([255, 51, 0]));
        assert_eq!(
            [0.0, 0.5, 1.0].map(|n| color.at(n)),
            [[0.0; 3], [0.5, 0.1, 0.0], [1.0, 0.2, 0.0]]
        );
        assert_eq!(color.at(1.5), color.at(1.0));
    }

    /// A view that somebody has kept says nothing about it either.
    #[test]
    fn a_view_that_does_not_play_says_nothing_about_it() {
        let view = View::first(&source(1, Semantics::Intensity));
        let mut value = serde_json::to_value(&view).unwrap();
        value.as_object_mut().unwrap().remove("playing").unwrap();
        assert_eq!(serde_json::from_value::<View>(value.clone()).unwrap(), view);
        for (name, playing, normal) in [
            ("x", Playing::X, Some(Axis::X)),
            ("y", Playing::Y, Some(Axis::Y)),
            ("z", Playing::Z, Some(Axis::Z)),
            ("time", Playing::Time, None),
        ] {
            value["playing"] = name.into();
            let view: View = serde_json::from_value(value.clone()).unwrap();
            assert_eq!((view.playing, playing.normal()), (Some(playing), normal));
        }
    }
}
