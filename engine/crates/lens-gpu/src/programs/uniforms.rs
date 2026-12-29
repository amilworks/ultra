//! What a shader reads about a pass, in the layout that WGSL prescribes.
//!
//! Every type has a twin of the same name in `shaders/`, with the same fields. The tests
//! compare the two. This is also where `f64` ends: slices go on as [`Fixed`] numbers, and
//! volumes in coordinates that count from a brick nearby.

use bytemuck::{Pod, Zeroable};
use lens_core::{
    Axis, VoxelType,
    color::{ColorMap, Rgb},
    glam::{DVec3, IVec2, IVec3, Mat3, UVec2, UVec3, Vec2, Vec3, Vec4},
    num::{self, narrow},
    view::{ChannelColor, Mixing, Projection, View, VolumeMode},
};
use lens_plan::{
    fixed::Fixed,
    frame::{self, PageWindow, Pass, PassKind, PlaneGrid, PlanePass, VolumePass},
};

use super::source::{lowest, range_ends};

/// Levels that the shaders have room for. No source has more.
pub(crate) const LEVELS: usize = 16;
/// Channels that the shaders have room for.
pub(crate) const CHANNELS: usize = View::MAX_CHANNELS;

#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct Channel {
    zero: Vec2,
    gain: f32,
    exponent: f32,
    color: Vec3,
    has_table: u32,
    invert: f32,
    turn: f32,
    gate: f32,
    base: f32,
    reach: Vec4,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct Window {
    first: IVec3,
    entry: i32,
    bricks: IVec3,
    stride: i32,
    steps: IVec3,
    pad: i32,
}

/// What all programs read.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct Picture {
    background: Vec3,
    channel_count: u32,
    pending: Vec3,
    level_count: u32,
    no_data: f32,
    no_label: u32,
    keeps_largest: u32,
    rays: i32,
    corner: IVec2,
    marks: u32,
    thresholds: u32,
    channels: [Channel; CHANNELS],
    windows: [Window; LEVELS],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct SliceLevel {
    start: IVec2,
    start_rest: UVec2,
    step: IVec2,
    step_rest: UVec2,
    size: IVec2,
    width: Vec2,
    first: i32,
    count: i32,
    ends: Vec2,
}

/// What the programs for slices read.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct Slice {
    right: IVec3,
    projection: u32,
    down: IVec3,
    every: i32,
    across: IVec3,
    pad_1: u32,
    brick: UVec3,
    pad_2: u32,
    levels: [SliceLevel; LEVELS],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct VolumeLevel {
    scale: Vec3,
    pad_1: u32,
    offset: Vec3,
    pad_2: u32,
    first: Vec3,
    pad_3: u32,
    last: Vec3,
    pad_4: u32,
}

/// What the programs for volumes read.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct Volume {
    origin: Vec3,
    plane_distance: f32,
    origin_du: Vec3,
    extinction: f32,
    origin_dv: Vec3,
    floor: f32,
    direction: Vec3,
    threshold: f32,
    direction_du: Vec3,
    lighting: f32,
    direction_dv: Vec3,
    finest: f32,
    low: Vec3,
    pad_1: u32,
    high: Vec3,
    eye: f32,
    low_cuts: Vec3,
    pad_2: u32,
    high_cuts: Vec3,
    pad_3: u32,
    texel: Vec3,
    pad_4: u32,
    to_world: [Vec4; 3],
    gradient_to_world: [Vec4; 3],
    levels: [VolumeLevel; LEVELS],
}

/// The second uniform, which depends on what is drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
#[expect(clippy::large_enum_variant, reason = "it lives until it has been copied to the GPU")]
pub(crate) enum Kind {
    Slice(Slice),
    Volume(Volume),
}

impl Kind {
    /// Enough for either.
    pub(crate) const SIZE: usize = {
        let (slice, volume) = (size_of::<Slice>(), size_of::<Volume>());
        if slice > volume { slice } else { volume }
    };

    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            Self::Slice(slice) => bytemuck::bytes_of(slice),
            Self::Volume(volume) => bytemuck::bytes_of(volume),
        }
    }
}

/// What a program draws: the picture of a pass, or a part of it whose pixels are divided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Part {
    /// The pixel that has the first ray.
    pub(crate) min: UVec2,
    /// Rays along an edge of a pixel, or parts of its slab. Each is drawn as a pixel of its own.
    pub(crate) rays: u32,
}

impl Part {
    /// All of it, with one ray per pixel.
    pub(crate) const WHOLE: Self = Self { min: UVec2::ZERO, rays: 1 };
}

/// Both uniforms of a pass. `voxel` is how the samples are stored, and `texture` the size of the
/// texture that holds them.
pub(crate) fn uniforms(
    pass: &Pass,
    part: Part,
    voxel: VoxelType,
    texture: UVec3,
) -> (Picture, Kind) {
    let [x, y, z] = Axis::ALL.map(Axis::index);
    match &pass.kind {
        PassKind::Plane(plane) => {
            let layout = plane.layout;
            let axes = [layout.right.axis, layout.down.axis, layout.normal].map(Axis::index);
            let window = |window: &_| Window::new(window, IVec3::ZERO, axes);
            let sought = |channel: &frame::Channel| {
                // The largest physical value is the smallest code if the slope is negative. Of a
                // threshold it is 1, whatever the slope is.
                let is_maximum = plane.projection == Projection::Maximum;
                let rises = channel.compares || channel.gain >= 0.0;
                let turn = if is_maximum == rises { 1.0 } else { -1.0 };
                Sought { turn, ..Sought::default() }
            };
            (picture(pass, part, voxel, sought, window), Kind::Slice(slice(pass, plane)))
        }
        PassKind::Volume(volume) => {
            let sought = |channel: &frame::Channel| Sought::new(volume, channel, voxel);
            let window = |window: &_| Window::new(window, anchor(window), [x, y, z]);
            let picture = picture(pass, part, voxel, sought, window);
            (picture, Kind::Volume(self::volume(pass, volume, part, texture)))
        }
    }
}

fn picture(
    pass: &Pass,
    part: Part,
    voxel: VoxelType,
    sought: impl Fn(&frame::Channel) -> Sought,
    window: impl Fn(&PageWindow) -> Window,
) -> Picture {
    let nothing = match pass.kind {
        // So that nobody takes the place for a dark sample, or for the end of the data.
        PassKind::Plane(_) => pass.pending,
        PassKind::Volume(_) => pass.background,
    };
    // Without a code, nothing is compared with this: see `has_holes`.
    let no_data = pass.no_data.map_or(0.0, |code| voxel.no_data(code));
    let mut out = Picture {
        background: unit(nothing),
        channel_count: count(pass.channels.len(), CHANNELS),
        pending: unit(pass.pending),
        level_count: count(pass.windows.len(), LEVELS),
        no_data: narrow(no_data),
        no_label: num::ceil_u32(no_data),
        keeps_largest: u32::from(pass.mixing == Mixing::Maximum),
        rays: num::to_i32(part.rays),
        corner: part.min.as_ivec2(),
        ..Picture::zeroed()
    };
    for ((bit, to), from) in (0..).zip(&mut out.channels).zip(&pass.channels) {
        out.marks |= u32::from(from.marks) << bit;
        out.thresholds |= u32::from(from.compares) << bit;
        let (color, has_table) = match from.color {
            ChannelColor::Solid(color) => (unit(color), false),
            // Its table would give the same.
            ChannelColor::Map(ColorMap::Gray) => (Vec3::ONE, false),
            ChannelColor::Map(_) => (Vec3::ZERO, true),
        };
        let Sought { turn, gate, base, reach } = sought(from);
        *to = Channel {
            zero: Vec2::from_array(from.zero),
            gain: from.gain,
            exponent: from.exponent,
            color,
            has_table: u32::from(has_table),
            invert: f32::from(u8::from(from.invert)),
            turn,
            gate,
            base,
            reach,
        };
    }
    for (to, from) in out.windows.iter_mut().zip(&pass.windows) {
        *to = window(from);
    }
    out
}

impl Window {
    /// `axes` are the axes of the source in the shader's order, and `anchor` is the brick
    /// from which the shader counts.
    fn new(window: &PageWindow, anchor: IVec3, axes: [usize; 3]) -> Self {
        let bricks = num::to_ivec3(window.dims);
        let first = num::to_ivec3(window.min) - anchor;
        let steps = IVec3::new(1, bricks.x, bricks.x * bricks.y);
        let pick = |v: IVec3| IVec3::from_array(axes.map(|axis| v[axis]));
        Self {
            first: pick(first),
            entry: num::to_i32(window.first),
            bricks: pick(bricks),
            stride: num::to_i32(window.stride()),
            steps: pick(steps),
            pad: 0,
        }
    }
}

fn slice(pass: &Pass, plane: &PlanePass) -> Slice {
    let order = pass.brick.order();
    let layout = plane.layout;
    let (right, down, across) = (layout.right.axis, layout.down.axis, layout.normal);
    // One step along an axis of the source, in the texture.
    let step = |axis: Axis| IVec3::from_array(order.map(|stored| i32::from(stored == axis)));
    let log2 = pass.brick.log2();
    let mut out = Slice {
        right: step(right),
        projection: u32::from(plane.projection == Projection::Mean),
        down: step(down),
        every: num::to_i32(plane.every.max(1)),
        across: step(across),
        brick: UVec3::new(log2[right.index()], log2[down.index()], log2[across.index()]),
        ..Slice::zeroed()
    };
    for (to, from) in out.levels.iter_mut().zip(&plane.levels) {
        let start = (from.grid.corner + from.grid.step / 2.0).to_array().map(Fixed::new);
        let step = from.grid.step.to_array().map(Fixed::new);
        *to = SliceLevel {
            start: IVec2::from_array(start.map(Fixed::whole)),
            start_rest: UVec2::from_array(start.map(Fixed::fraction)),
            step: IVec2::from_array(step.map(Fixed::whole)),
            step_rest: UVec2::from_array(step.map(Fixed::fraction)),
            size: from.grid.size.as_ivec2(),
            width: width(pass, &from.grid),
            first: num::to_i32(from.first),
            count: num::to_i32(from.count),
            ends: from.ends,
        };
    }
    out
}

/// The box that a pixel averages, in samples. 0 stands for the nearest sample.
fn width(pass: &Pass, grid: &PlaneGrid) -> Vec2 {
    if pass.labels { Vec2::ZERO } else { grid.step.map(|step| pass.filter.width(step)).as_vec2() }
}

/// The brick from which a volume's coordinates are counted. It is one of the first in sight.
/// Every third brick can be it, because the planes of all previews then lie where they would
/// lie if the coordinates were counted from sample 0.
fn anchor(window: &PageWindow) -> IVec3 {
    num::to_ivec3(window.min / 3 * 3)
}

fn volume(pass: &Pass, volume: &VolumePass, part: Part, texture: UVec3) -> Volume {
    let anchors = pass.windows.iter().map(|w| anchor(w) * num::to_ivec3(pass.brick.size()));
    let first = anchors.clone().next().unwrap_or(IVec3::ZERO).as_dvec3();
    let cuts = |[x, y, z]: [Option<u32>; 3]| {
        // Far away from every sample.
        let place = |cut: Option<u32>, anchor: f64| {
            narrow(cut.map_or(1e9, |sample| f64::from(sample) - anchor))
        };
        Vec3::new(place(x, first.x), place(y, first.y), place(z, first.z))
    };
    let [x_low, x_high, y_low, y_high, z_low, z_high] = volume.faces;
    let rays = volume.rays.part(part.min, part.rays);
    // Positions on a ray are counted from near the middle of the box, not from an eye that can
    // be far away.
    let middle = (volume.low + volume.high) / 2.0;
    let (start, direction) = volume.rays.at(pass.rect.size.as_dvec2() / 2.0);
    let near = (middle - start).dot(direction) / direction.length_squared();
    let near = if near.is_finite() { near } else { 0.0 };
    let mut out = Volume {
        origin: (rays.origin + near * rays.direction - first).as_vec3(),
        plane_distance: volume.plane_distance,
        origin_du: (rays.origin_du + near * rays.direction_du).as_vec3(),
        extinction: volume.extinction,
        origin_dv: (rays.origin_dv + near * rays.direction_dv).as_vec3(),
        floor: volume.floor,
        direction: rays.direction.as_vec3(),
        threshold: volume.threshold,
        direction_du: rays.direction_du.as_vec3(),
        lighting: volume.lighting,
        direction_dv: rays.direction_dv.as_vec3(),
        finest: volume.finest,
        low: (volume.low - first).as_vec3(),
        high: (volume.high - first).as_vec3(),
        eye: if volume.from_eye { narrow(-near) } else { -1e30 },
        low_cuts: cuts([x_low, y_low, z_low]),
        high_cuts: cuts([x_high, y_high, z_high]),
        texel: (DVec3::ONE / texture.as_dvec3()).as_vec3(),
        to_world: columns(volume.to_world),
        gradient_to_world: columns(volume.gradient_to_world),
        ..Volume::zeroed()
    };
    for ((to, from), anchor) in out.levels.iter_mut().zip(&volume.levels).zip(anchors) {
        *to = VolumeLevel {
            scale: from.scale.as_vec3(),
            offset: (from.scale * first + from.offset - anchor.as_dvec3()).as_vec3(),
            first: (num::to_ivec3(from.first) - anchor).as_vec3(),
            last: (num::to_ivec3(from.last) - anchor).as_vec3(),
            ..VolumeLevel::zeroed()
        };
    }
    out
}

/// What a mode or projection looks for in a channel. The shader has the same fields in `Channel`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sought {
    turn: f32,
    gate: f32,
    base: f32,
    reach: Vec4,
}

impl Sought {
    fn new(volume: &VolumePass, channel: &frame::Channel, voxel: VoxelType) -> Self {
        // A projection inverts afterwards.
        let inverts = match volume.mode {
            VolumeMode::Maximum | VolumeMode::Mean => false,
            VolumeMode::Composite | VolumeMode::Surface => channel.invert,
        };
        let larger_counts = (channel.gain > 0.0) != inverts;
        let turn = if larger_counts { 1.0 } else { -1.0 };
        let [smallest, largest] = range_ends(voxel);
        let [zero, rest] = channel.zero;
        let gate = first_place(volume, channel).map_or(f32::MIN, |place| {
            turn * narrow(place / f64::from(channel.gain) + f64::from(rest))
        });
        Self {
            turn,
            gate,
            base: turn * (lowest(voxel) - zero),
            reach: turn * if larger_counts { largest } else { smallest },
        }
    }
}

/// Where in a channel's window a mode begins to show something, a hair on the safe side.
/// Everything above it counts, or everything below it if the channel is inverted. `None` if
/// everything counts, even what lies outside the window.
fn first_place(volume: &VolumePass, channel: &frame::Channel) -> Option<f64> {
    let place = |brightness: f32| f64::from(brightness).powf(1.0 / f64::from(channel.exponent));
    match volume.mode {
        // Below the window everything looks the same.
        VolumeMode::Maximum | VolumeMode::Mean => Some(0.0),
        // What is quite dark never counts, so the ends of the window are exact.
        VolumeMode::Composite if volume.floor <= 0.0 => Some(f64::from(u8::from(channel.invert))),
        VolumeMode::Surface if volume.threshold <= 0.0 => None,
        VolumeMode::Composite | VolumeMode::Surface => {
            let least =
                if volume.mode == VolumeMode::Surface { volume.threshold } else { volume.floor };
            Some(if channel.invert { place(1.0 - least) + 1e-5 } else { place(least) - 1e-5 })
        }
    }
}

fn unit(color: Rgb) -> Vec3 {
    let [r, g, b] = color.unit().map(narrow);
    Vec3::new(r, g, b)
}

fn count(len: usize, limit: usize) -> u32 {
    u32::try_from(len.min(limit)).unwrap_or(0)
}

/// A matrix as WGSL stores it: every column takes the place of four numbers.
fn columns(matrix: Mat3) -> [Vec4; 3] {
    [matrix.x_axis, matrix.y_axis, matrix.z_axis].map(|column| column.extend(0.0))
}

/// Whether a pass shows labels. 32-bit numbers are never anything else.
pub(crate) fn shows_labels(pass: &Pass, voxel: VoxelType) -> bool {
    pass.labels || voxel == VoxelType::U32
}

/// Whether samples of a pass can be missing.
pub(crate) fn has_holes(pass: &Pass, voxel: VoxelType) -> bool {
    voxel == VoxelType::F32 || pass.no_data.is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    /// Name and offset of every field, without those that only take up space.
    macro_rules! fields {
        ($type:ty: $($field:ident),+) => {
            (
                stringify!($type),
                size_of::<$type>(),
                vec![$((stringify!($field), offset_of!($type, $field))),+],
            )
        };
    }

    type Twin = (&'static str, usize, Vec<(&'static str, usize)>);

    fn compare(shader: &str, twins: &[Twin]) {
        let module = naga::front::wgsl::parse_str(shader).unwrap();
        for (name, size, fields) in twins {
            let (_, twin) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(*name))
                .unwrap_or_else(|| panic!("no {name}"));
            let naga::TypeInner::Struct { members, span } = &twin.inner else {
                panic!("{name} is no struct")
            };
            let found: Vec<_> =
                members.iter().map(|m| (m.name.as_deref().unwrap(), m.offset as usize)).collect();
            assert_eq!(&found, fields, "{name}");
            assert_eq!(*span as usize, *size, "{name}");
        }
    }

    #[test]
    fn both_languages_agree_on_every_field() {
        use crate::programs::source::Variant;
        let picture = || {
            [
                fields!(
                    Channel: zero, gain, exponent, color, has_table, invert, turn, gate, base,
                    reach
                ),
                fields!(Window: first, entry, bricks, stride, steps),
                fields!(
                    Picture: background, channel_count, pending, level_count, no_data, no_label,
                    keeps_largest, rays, corner, marks, thresholds, channels, windows
                ),
            ]
        };
        let (mut slices, mut volumes) = (0, 0);
        for variant in Variant::all() {
            let mut twins = picture().to_vec();
            if variant.is_volume() {
                volumes += 1;
                twins.extend([
                    fields!(VolumeLevel: scale, offset, first, last),
                    fields!(
                        Volume: origin, plane_distance, origin_du, extinction, origin_dv, floor,
                        direction, threshold, direction_du, lighting, direction_dv, finest, low,
                        high, eye, low_cuts, high_cuts, texel, to_world,
                        gradient_to_world, levels
                    ),
                ]);
            } else if variant.is_slice() {
                slices += 1;
                twins.extend([
                    fields!(
                        SliceLevel: start, start_rest, step, step_rest, size, width, first, count,
                        ends
                    ),
                    fields!(Slice: right, projection, down, every, across, brick, levels),
                ]);
            }
            compare(&variant.text(), &twins);
        }
        assert!(slices > 0 && volumes > 0);
    }
}
