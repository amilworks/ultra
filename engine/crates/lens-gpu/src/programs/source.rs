//! Puts the text of a program together.
//!
//! What a pass decides once for all of its pixels is written into the program as a constant.
//! The compiler then removes every branch that is not taken. Uniforms hold only what changes
//! from picture to picture.

use lens_core::{
    VoxelType,
    average::Average,
    color::{MARKS, Rgb},
    glam::{UVec3, Vec4},
    num,
    tone::OUTSIDE,
    view::{Projection, VolumeMode},
};
use lens_plan::frame::{Filter, Pass, PassKind};

use super::{
    rays_per_pixel,
    tile::Yield,
    uniforms::{CHANNELS, has_holes, shows_labels},
};

/// A program: everything that is decided when it is compiled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Variant {
    voxel: VoxelType,
    /// Whether samples can be missing.
    holes: bool,
    task: Task,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Task {
    Slice,
    LabelSlice,
    /// Some slices of a thick slab, for one of several parts of a pixel.
    SlabPart {
        is_mean: bool,
    },
    Volume {
        mode: VolumeMode,
        read: Read,
        /// Channels that are looked at together.
        lanes: u32,
        /// The exponents of a brick's edges.
        brick: UVec3,
        /// Whether planes lie in the middle between two layers of samples too.
        middles: bool,
        /// Whether it only finds values, for one of several rays of a pixel.
        is_ray: bool,
    },
    LabelVolume {
        brick: UVec3,
    },
    /// Makes pixels out of rays.
    Gather {
        yields: Yield,
        is_mean: bool,
    },
}

/// How a value between samples is found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Read {
    /// It is that of the nearest sample.
    Nearest,
    /// From eight samples, as it is defined.
    Exact,
    /// By the GPU's own filter.
    Fast,
}

impl Variant {
    /// The program for a pass whose samples are stored as `voxel`.
    pub(crate) fn new(pass: &Pass, voxel: VoxelType) -> Self {
        let holes = has_holes(pass, voxel);
        let labels = shows_labels(pass, voxel);
        let brick = pass.brick.log2();
        let task = match &pass.kind {
            PassKind::Plane(_) if labels => Task::LabelSlice,
            PassKind::Plane(plane) if rays_per_pixel(pass, voxel) > 1 => {
                Task::SlabPart { is_mean: plane.projection == Projection::Mean }
            }
            PassKind::Plane(_) => Task::Slice,
            PassKind::Volume(_) if labels => Task::LabelVolume { brick },
            PassKind::Volume(volume) => {
                let read = match pass.filter {
                    Filter::Nearest => Read::Nearest,
                    // The filter would blend the mark of a missing sample with its
                    // neighbours, and floats cannot be filtered everywhere.
                    Filter::Fast if !holes => Read::Fast,
                    Filter::Linear | Filter::Fast => Read::Exact,
                };
                let lanes = match volume.mode {
                    VolumeMode::Maximum | VolumeMode::Mean => 1,
                    VolumeMode::Composite | VolumeMode::Surface => {
                        let count = pass.channels.len().clamp(1, CHANNELS).next_power_of_two();
                        u32::try_from(count).unwrap_or(1)
                    }
                };
                let gathers = matches!(volume.mode, VolumeMode::Maximum | VolumeMode::Mean);
                let is_ray = gathers && volume.rays_per_pixel > 1;
                let middles = read != Read::Fast && volume.plane_distance.fract() != 0.0;
                Task::Volume { mode: volume.mode, read, lanes, brick, middles, is_ray }
            }
        };
        Self { voxel, holes, task }
    }

    /// What the program draws, be it for pixels or for their rays.
    pub(crate) const fn yields(self) -> Yield {
        match self.task {
            Task::Volume { is_ray: true, .. } | Task::SlabPart { .. } => Yield::Values,
            _ => Yield::Colors,
        }
    }

    /// The program that makes pixels out of the rays that this one draws.
    pub(crate) const fn gathering(self) -> Self {
        let is_mean = matches!(
            self.task,
            Task::Volume { mode: VolumeMode::Mean, .. } | Task::SlabPart { is_mean: true }
        );
        let task = Task::Gather { yields: self.yields(), is_mean };
        Self { voxel: self.voxel, holes: false, task }
    }

    /// What it reads from a tile.
    pub(crate) const fn gathers(self) -> Option<Yield> {
        match self.task {
            Task::Gather { yields, .. } => Some(yields),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(crate) const fn is_volume(self) -> bool {
        matches!(self.task, Task::Volume { .. } | Task::LabelVolume { .. })
    }

    #[cfg(test)]
    pub(crate) const fn is_slice(self) -> bool {
        matches!(self.task, Task::Slice | Task::LabelSlice | Task::SlabPart { .. })
    }

    /// The function that places the corners of what is drawn, and the one that computes a pixel.
    pub(crate) const fn entry_points(self) -> (&'static str, &'static str) {
        let pixel = match self.task {
            Task::Slice => "slice_of_values",
            Task::LabelSlice => "slice_of_labels",
            Task::SlabPart { .. } => return ("everywhere_in_channel", "part_of_slab"),
            Task::Volume { mode: VolumeMode::Maximum, is_ray: true, .. } => {
                return ("everywhere_in_channel", "largest_on_ray");
            }
            Task::Volume { mode: VolumeMode::Mean, is_ray: true, .. } => {
                return ("everywhere_in_channel", "mean_on_ray");
            }
            Task::Volume { mode, .. } => match mode {
                VolumeMode::Maximum => "volume_maximum",
                VolumeMode::Mean => "volume_mean",
                VolumeMode::Composite => "volume_composite",
                VolumeMode::Surface => "volume_surface",
            },
            Task::LabelVolume { .. } => "volume_of_labels",
            Task::Gather { yields: Yield::Colors, .. } => "average_of_rays",
            Task::Gather { yields: Yield::Values, .. } => "gathered_rays",
        };
        ("everywhere", pixel)
    }

    /// The program in WGSL.
    pub(crate) fn text(self) -> String {
        let mut out = self.constants();
        out.push_str(include_str!("../shaders/picture.wgsl"));
        match self.task {
            Task::Slice | Task::LabelSlice | Task::SlabPart { .. } => {
                out.push_str(include_str!("../shaders/slice.wgsl"));
            }
            Task::Volume { mode, read, lanes, brick, middles, is_ray } => {
                out.push_str(&volume_constants(lanes, brick, read == Read::Nearest));
                out.push_str(&format!(
                    "const EXACT: bool = {};\n\
                     const MIDDLES: bool = {middles};\n\
                     const IS_RAY: bool = {is_ray};\n",
                    read != Read::Fast,
                ));
                let read = match read {
                    Read::Nearest | Read::Exact => include_str!("../shaders/exact.wgsl"),
                    Read::Fast => include_str!("../shaders/fast.wgsl"),
                };
                let light = include_str!("../shaders/light.wgsl");
                let shade = include_str!("../shaders/shade.wgsl");
                let parts: &[&str] = match mode {
                    VolumeMode::Maximum => &[include_str!("../shaders/maximum.wgsl")],
                    VolumeMode::Mean => &[include_str!("../shaders/mean.wgsl")],
                    VolumeMode::Composite => {
                        &[light, shade, include_str!("../shaders/composite.wgsl")]
                    }
                    VolumeMode::Surface => &[light, shade, include_str!("../shaders/surface.wgsl")],
                };
                let shared = [
                    include_str!("../shaders/volume.wgsl"),
                    include_str!("../shaders/march.wgsl"),
                    include_str!("../shaders/read.wgsl"),
                    read,
                ];
                for part in shared.iter().chain(parts) {
                    write_out(part, lanes, &mut out);
                }
            }
            Task::LabelVolume { brick } => {
                out.push_str(&volume_constants(1, brick, true));
                let [low, high] = range_ends(self.voxel).map(vector);
                out.push_str(&format!(
                    "const RANGE_LOW: vec4f = {low};\nconst RANGE_HIGH: vec4f = {high};\n"
                ));
                out.push_str(include_str!("../shaders/volume.wgsl"));
                out.push_str(include_str!("../shaders/light.wgsl"));
                out.push_str(include_str!("../shaders/solid.wgsl"));
            }
            Task::Gather { yields: Yield::Colors, .. } => {
                out.push_str(include_str!("../shaders/average.wgsl"));
            }
            Task::Gather { yields: Yield::Values, is_mean } => {
                out.push_str(&format!("const IS_MEAN: bool = {is_mean};\n"));
                out.push_str(include_str!("../shaders/gather.wgsl"));
            }
        }
        out
    }

    /// What every program needs: the numbers of `lens_core`, and what turns texels into codes.
    /// Their formats are in `atlas.rs`.
    fn constants(self) -> String {
        // Ranges begin with their lower end, which is stored like a sample.
        let [code, _] = range_ends(self.voxel);
        format!(
            "const EDGE: f32 = {:?};\n\
             const NEEDED: f32 = {:?};\n\
             const HOLES: bool = {};\n\
             const FLOATS: bool = {};\n\
             const WIDE_LABELS: bool = {};\n\
             const CODE: vec2f = {}.xy;\n\
             const LOWEST: f32 = {:?};\n\
             const OUTSIDE: f32 = {:?};\n\
             const MARK_BELOW: vec3f = {};\n\
             const MARK_ABOVE: vec3f = {};\n",
            num::EDGE,
            Average::NEEDED,
            self.holes,
            self.voxel == VoxelType::F32,
            self.voxel == VoxelType::U32,
            vector(code),
            lowest(self.voxel),
            OUTSIDE,
            color(MARKS[0]),
            color(MARKS[1]),
        )
    }

    /// Every program there is, with a few sizes of bricks.
    #[cfg(test)]
    pub(crate) fn all() -> Vec<Self> {
        use VoxelType::{F32, I16, U8, U16, U32};
        let bricks = [UVec3::splat(6), UVec3::new(5, 5, 3)];
        let mut all = Vec::new();
        for voxel in [U8, U16, I16, U32, F32] {
            for holes in [false, true] {
                if voxel == F32 && !holes {
                    continue;
                }
                let mut push = |task| all.push(Self { voxel, holes, task });
                push(Task::LabelSlice);
                push(Task::LabelVolume { brick: bricks[usize::from(holes)] });
                push(Task::Gather { yields: Yield::Colors, is_mean: false });
                for is_mean in [false, true] {
                    push(Task::Gather { yields: Yield::Values, is_mean });
                }
                if voxel == U32 {
                    continue;
                }
                push(Task::Slice);
                push(Task::SlabPart { is_mean: holes });
                for read in [Read::Nearest, Read::Exact, Read::Fast] {
                    if read == Read::Fast && holes {
                        continue;
                    }
                    let brick = bricks[usize::from(read == Read::Nearest)];
                    for mode in [VolumeMode::Maximum, VolumeMode::Mean] {
                        let middles = read != Read::Fast && mode != VolumeMode::Mean;
                        for is_ray in [false, true] {
                            push(Task::Volume { mode, read, lanes: 1, brick, middles, is_ray });
                        }
                    }
                    for mode in [VolumeMode::Composite, VolumeMode::Surface] {
                        let middles = read != Read::Fast;
                        for lanes in [1, 2, 4, 8] {
                            let is_ray = false;
                            push(Task::Volume { mode, read, lanes, brick, middles, is_ray });
                        }
                    }
                }
            }
        }
        all
    }
}

/// What a texel of a cell's range is multiplied with to get the smallest and the largest number.
/// The number of a code is what `atlas.rs` stores for it: the code less [`lowest`].
pub(crate) const fn range_ends(voxel: VoxelType) -> [Vec4; 2] {
    match voxel {
        VoxelType::U8 | VoxelType::U32 => {
            [Vec4::new(255.0, 0.0, 0.0, 0.0), Vec4::new(0.0, 255.0, 0.0, 0.0)]
        }
        VoxelType::U16 | VoxelType::I16 => {
            [Vec4::new(255.0, 65280.0, 0.0, 0.0), Vec4::new(0.0, 0.0, 255.0, 65280.0)]
        }
        VoxelType::F32 => [Vec4::X, Vec4::Y],
    }
}

/// The code that is stored as 0.
pub(crate) const fn lowest(voxel: VoxelType) -> f32 {
    match voxel {
        VoxelType::I16 => -32768.0,
        VoxelType::U8 | VoxelType::U16 | VoxelType::U32 | VoxelType::F32 => 0.0,
    }
}

fn color(color: Rgb) -> String {
    let [r, g, b] = color.unit().map(num::narrow);
    format!("vec3f({r:?}, {g:?}, {b:?})")
}

fn vector(numbers: Vec4) -> String {
    let [x, y, z, w] = numbers.to_array();
    format!("vec4f({x:?}, {y:?}, {z:?}, {w:?})")
}

/// Every loop over lanes begins with this line.
const EACH_LANE: &str = "for (var lane = 0u; lane < LANES; lane += 1u) {";

/// Appends a part of a program in which loops over lanes are written out: once for every lane,
/// with `lane` as a constant. Browsers do not do that by themselves, and a loop inside of the
/// loop along the ray, or an array that is read at a variable place, costs more than all the
/// rest.
fn write_out(part: &str, lanes: u32, out: &mut String) {
    let mut lines = part.lines();
    while let Some(line) = lines.next() {
        if line.trim_start() != EACH_LANE {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        let indent = &line[..line.len() - EACH_LANE.len()];
        let end = format!("{indent}}}");
        let body: Vec<&str> = lines.by_ref().take_while(|line| *line != end).collect();
        for lane in 0..lanes {
            out.push_str(&format!("{indent}{{\n{indent}  const lane = {lane}u;\n"));
            for line in &body {
                out.push_str(line);
                out.push('\n');
            }
            out.push_str(&end);
            out.push('\n');
        }
    }
}

fn volume_constants(lanes: u32, brick: UVec3, is_nearest: bool) -> String {
    let UVec3 { x, y, z } = brick;
    format!(
        "const LANES: u32 = {lanes}u;\n\
         const BRICK: vec3u = vec3u({x}u, {y}u, {z}u);\n\
         const NEAREST: bool = {is_nearest};\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::{
        back::glsl,
        valid::{Capabilities, ValidationFlags, Validator},
    };

    /// What tiles hold is left out: a program that gathers has one type more.
    #[test]
    fn programs_read_one_type_of_texture() {
        for variant in Variant::all() {
            let module = naga::front::wgsl::parse_str(&variant.text()).unwrap();
            let is_image = |ty| matches!(module.types[ty].inner, naga::TypeInner::Image { .. });
            let mut types: Vec<_> = module
                .global_variables
                .iter()
                .filter(|(_, it)| it.binding.is_some_and(|at| at.group == 0) && is_image(it.ty))
                .map(|(_, it)| it.ty)
                .collect();
            assert_eq!(types.len(), 4);
            types.dedup();
            assert_eq!(types.len(), 1, "{variant:?}");
        }
    }

    /// Everything is correct WGSL without extensions, and can become the GLSL of `WebGL2`.
    #[test]
    fn every_program_is_valid_on_every_interface() {
        let variants = Variant::all();
        assert!(variants.len() > 100);
        for variant in variants {
            let text = variant.text();
            let module = naga::front::wgsl::parse_str(&text)
                .unwrap_or_else(|e| panic!("{variant:?}\n{}", e.emit_to_string(&text)));
            let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{variant:?}\n{}", e.emit_to_string(&text)));
            let (corners, pixel) = variant.entry_points();
            for (stage, entry) in
                [(naga::ShaderStage::Vertex, corners), (naga::ShaderStage::Fragment, pixel)]
            {
                let options = glsl::Options {
                    version: glsl::Version::Embedded { version: 300, is_webgl: true },
                    ..Default::default()
                };
                let pipeline = glsl::PipelineOptions {
                    shader_stage: stage,
                    entry_point: entry.to_owned(),
                    multiview: None,
                };
                let mut out = String::new();
                glsl::Writer::new(
                    &mut out,
                    &module,
                    &info,
                    &options,
                    &pipeline,
                    naga::proc::BoundsCheckPolicies::default(),
                )
                .and_then(|mut writer| writer.write())
                .unwrap_or_else(|e| panic!("{variant:?} {entry}: {e}"));
            }
        }
    }
}
