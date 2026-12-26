//! The shaders that turn bricks into pixels.
//!
//! `docs/picture.md` defines what they compute. The text is in `shaders/`: one part that all
//! programs share, one for slices, and several for volumes, of which each program takes those
//! it needs. [`source`] puts them together.

mod inputs;
mod source;
mod tile;
mod uniforms;

use std::ops::Range;

use lens_core::{VoxelType, color::Rgb, glam::UVec2, num};
use lens_plan::frame::{Pass, PassKind, PlanePass, Rect};

use crate::{
    Gpu, Renderer,
    atlas::Atlas,
    compiler::{Compiler, Preparation},
    picture::Sheet,
};
pub(crate) use inputs::Inputs;
use source::Variant;
use tile::{Tile, Yield};
use uniforms::Part;

/// All programs, compiled when they are first needed.
#[derive(Debug)]
pub(crate) struct Programs {
    layouts: Layouts,
    sampler: wgpu::Sampler,
    compiler: Box<dyn Compiler>,
    /// A handful, so a search is as fast as anything.
    programs: Vec<(Variant, Program)>,
    /// `None` until pixels have several rays.
    colors: Option<Tile>,
    values: Option<Tile>,
}

#[derive(Debug)]
enum Program {
    Draft(Draft),
    Compiled(wgpu::RenderPipeline),
}

/// What programs bind.
#[derive(Debug)]
struct Layouts {
    /// For samples that the GPU can filter, and for those that it cannot.
    filtered: wgpu::BindGroupLayout,
    unfiltered: wgpu::BindGroupLayout,
    /// For rays that are gathered.
    colors: wgpu::BindGroupLayout,
    values: wgpu::BindGroupLayout,
}

impl Layouts {
    fn new(gpu: &Gpu) -> Self {
        Self {
            filtered: Self::pass(gpu, true),
            unfiltered: Self::pass(gpu, false),
            colors: Yield::Colors.layout(gpu),
            values: Yield::Values.layout(gpu),
        }
    }

    /// What `picture.wgsl` and the uniforms of slices and volumes need.
    fn pass(gpu: &Gpu, filterable: bool) -> wgpu::BindGroupLayout {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        // All of one type (`picture.wgsl`).
        let texture = |filterable| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        };
        gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pass"),
            entries: &[
                entry(0, uniform),
                entry(1, uniform),
                entry(2, texture(filterable)),
                entry(3, texture(false)),
                entry(4, texture(false)),
                entry(5, texture(true)),
                entry(6, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        })
    }

    fn of_pass(&self, filterable: bool) -> &wgpu::BindGroupLayout {
        if filterable { &self.filtered } else { &self.unfiltered }
    }

    fn of_rays(&self, yields: Yield) -> &wgpu::BindGroupLayout {
        match yields {
            Yield::Colors => &self.colors,
            Yield::Values => &self.values,
        }
    }
}

impl Programs {
    pub(crate) fn new(gpu: &Gpu, compiler: Box<dyn Compiler>) -> Self {
        let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("samples"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let layouts = Layouts::new(gpu);
        Self { layouts, sampler, compiler, programs: Vec::new(), colors: None, values: None }
    }

    /// Compiles what a pass needs.
    pub(crate) fn prepare(&mut self, gpu: &Gpu, pass: &Pass, atlas: &Atlas) -> Preparation {
        let needed = needed(pass, atlas.voxel).into_iter().flatten();
        let compiled = needed.map(|variant| self.compile(gpu, variant, atlas.is_filterable()));
        compiled.max().unwrap_or(Preparation::Ready)
    }

    /// Begins one of the programs that a pass may need later. Returns whether it is on its way.
    pub(crate) fn begin(&mut self, gpu: &Gpu, pass: &Pass, which: usize, atlas: &Atlas) -> bool {
        let needed = needed(pass, atlas.voxel);
        let Some(variant) = needed.get(which).copied().flatten() else { return false };
        let number = self.place(gpu, variant, atlas.is_filterable());
        let Some((_, Program::Draft(draft))) = self.programs.get(number) else { return false };
        self.compiler.begin(number, &|| draft.compile(gpu))
    }

    /// Whether [`prepare`](Self::prepare) returns only when they are there.
    pub(crate) fn are_waited_for(&self) -> bool {
        self.compiler.is_waiting()
    }

    /// Whether those that nobody needs yet may be [begun](Self::begin).
    pub(crate) fn may_begin(&self) -> bool {
        self.compiler.may_begin()
    }

    /// Whether the first one is still to come, and will be waited for.
    pub(crate) fn is_cold(&self) -> bool {
        self.programs.is_empty() && self.are_waited_for()
    }

    /// Draws the pixels of `rects`, which the GPU works on together. With `keep`, the rest of the
    /// sheet stays as it is, otherwise it becomes background. As long as the programs are not
    /// there, nothing else happens.
    pub(crate) fn draw(
        &mut self,
        gpu: &Gpu,
        pass: &Pass,
        atlas: Option<&Atlas>,
        inputs: &mut Option<Inputs>,
        sheet: &Sheet,
        rects: &[Rect],
        keep: bool,
    ) {
        let clear = wgpu::LoadOp::Clear(unit(pass.background));
        let mut load = if keep { wgpu::LoadOp::Load } else { clear };
        let area = shown(pass, sheet);
        let areas = rects.iter().filter_map(|rect| common(*rect, area?));
        let areas: Vec<Rect> = areas.collect();
        let Some(atlas) = atlas.filter(|_| !areas.is_empty()) else {
            fill(gpu, sheet, load);
            return;
        };
        self.prepare(gpu, pass, atlas);
        let filterable = atlas.is_filterable();
        let variant = Variant::new(pass, atlas.voxel);
        let inputs = inputs.get_or_insert_with(|| Inputs::new(gpu));
        let rays = rays_per_pixel(pass, atlas.voxel);
        if rays == 1 {
            let mut encoder = encoder(gpu);
            let layout = self.layouts.of_pass(filterable);
            let group = inputs.write(gpu, pass, Part::WHOLE, atlas, layout, &self.sampler);
            let mut commands = begin(&mut encoder, &sheet.view, load);
            paint(&mut commands, self.program(variant), &[group], &areas, 0..3);
            drop(commands);
            gpu.queue.submit([encoder.finish()]);
            return;
        }

        let gathering = variant.gathering();
        let layers = self.reserve(gpu, variant.yields(), pass.channels.len());
        let Self { layouts, sampler, colors, values, .. } = &*self;
        let Some(tile) = (match variant.yields() {
            Yield::Colors => colors,
            Yield::Values => values,
        }) else {
            return;
        };
        for (corner, piece) in areas.iter().flat_map(|area| tile.pieces(*area, rays)) {
            // Every piece is handed over on its own, because the uniforms are used again.
            let mut encoder = encoder(gpu);
            let part = Part { min: corner, rays };
            let layout = layouts.of_pass(filterable);
            let group = inputs.write(gpu, pass, part, atlas, layout, sampler);
            let whole = Rect { min: (piece.min - corner) * rays, size: piece.size * rays };
            for (layer, view) in (0..layers).zip(&tile.layers) {
                let mut commands = begin(&mut encoder, view, clear);
                let corners = layer * 3..layer * 3 + 3;
                paint(&mut commands, self.program(variant), &[group], &[whole], corners);
            }
            let mut commands = begin(&mut encoder, &sheet.view, load);
            let groups = [group, &tile.group];
            paint(&mut commands, self.program(gathering), &groups, &[piece], 0..3);
            drop(commands);
            gpu.queue.submit([encoder.finish()]);
            load = wgpu::LoadOp::Load;
        }
    }

    /// Makes sure that there is a tile for this many channels. Returns how many of its layers
    /// are drawn.
    fn reserve(&mut self, gpu: &Gpu, yields: Yield, channels: usize) -> u32 {
        let (slot, count) = match yields {
            Yield::Colors => (&mut self.colors, 1),
            Yield::Values => (&mut self.values, channels.min(uniforms::CHANNELS)),
        };
        if slot.as_ref().is_none_or(|tile| tile.layers.len() < count) {
            // The old one goes first, so that there is never memory for two.
            *slot = None;
            *slot = Some(Tile::new(gpu, yields, self.layouts.of_rays(yields), count));
        }
        u32::try_from(count).unwrap_or(1)
    }

    /// The number of a program. A new one is a draft at first.
    fn place(&mut self, gpu: &Gpu, variant: Variant, filterable: bool) -> usize {
        let Self { layouts, programs, .. } = self;
        let known = programs.iter().position(|(there, _)| *there == variant);
        known.unwrap_or_else(|| {
            let pass = Some(layouts.of_pass(filterable));
            let rays = variant.gathers().map(|yields| layouts.of_rays(yields));
            // `None` stands for a group without anything. It need not be set, but Safari then
            // refuses to draw.
            let groups: Vec<_> = [pass, rays].into_iter().filter(Option::is_some).collect();
            programs.push((variant, Program::Draft(Draft::new(gpu, variant, &groups))));
            programs.len() - 1
        })
    }

    fn compile(&mut self, gpu: &Gpu, variant: Variant, filterable: bool) -> Preparation {
        let number = self.place(gpu, variant, filterable);
        let Self { compiler, programs, .. } = self;
        let Some((_, program)) = programs.get_mut(number) else { return Preparation::Compiling };
        let Program::Draft(draft) = program else { return Preparation::Ready };
        let Some(compiled) = compiler.compile(number, &|| draft.compile(gpu)) else {
            return Preparation::Compiling;
        };
        *program = Program::Compiled(compiled);
        Preparation::Compiled
    }

    fn program(&self, variant: Variant) -> Option<&wgpu::RenderPipeline> {
        self.programs.iter().find_map(|(there, program)| match program {
            Program::Compiled(program) if *there == variant => Some(program),
            _ => None,
        })
    }
}

fn encoder(gpu: &Gpu) -> wgpu::CommandEncoder {
    let label = Some("pass");
    gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label })
}

/// Starts to draw to a texture.
fn begin<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
        })],
        ..Default::default()
    })
}

/// Gives all of a sheet a colour, or leaves it as it is.
pub(crate) fn fill(gpu: &Gpu, sheet: &Sheet, load: wgpu::LoadOp<wgpu::Color>) {
    let mut encoder = encoder(gpu);
    drop(begin(&mut encoder, &sheet.view, load));
    gpu.queue.submit([encoder.finish()]);
}

/// Lets a program compute the pixels of some areas.
fn paint(
    commands: &mut wgpu::RenderPass<'_>,
    program: Option<&wgpu::RenderPipeline>,
    groups: &[&wgpu::BindGroup],
    areas: &[Rect],
    corners: Range<u32>,
) {
    let Some(program) = program else { return };
    commands.set_pipeline(program);
    for (index, group) in (0..).zip(groups) {
        commands.set_bind_group(index, *group, &[]);
    }
    for Rect { min, size } in areas {
        commands.set_scissor_rect(min.x, min.y, size.x, size.y);
        commands.draw(corners.clone(), 0..1);
    }
}

fn unit(color: Rgb) -> wgpu::Color {
    let [r, g, b] = color.unit();
    wgpu::Color { r, g, b, a: 1.0 }
}

/// Samples that a pixel reads one after the other, if a slab can be divided into such parts.
const READS: f64 = 512.0;
/// The most parts of a slab along an edge of a pixel.
const PARTS: u32 = 16;

/// The programs of a pass, in the order in which they draw.
fn needed(pass: &Pass, voxel: VoxelType) -> [Option<Variant>; Renderer::PROGRAMS] {
    let variant = Variant::new(pass, voxel);
    let gathers = rays_per_pixel(pass, voxel) > 1;
    [Some(variant), gathers.then(|| variant.gathering())]
}

/// Rays along an edge of a pixel, or parts of its slab.
fn rays_per_pixel(pass: &Pass, voxel: VoxelType) -> u32 {
    match &pass.kind {
        _ if uniforms::shows_labels(pass, voxel) => 1,
        PassKind::Volume(volume) => volume.rays_per_pixel.max(1),
        PassKind::Plane(plane) => parts_per_pixel(pass, plane),
    }
}

/// Parts along an edge of a pixel that share the slices of a slab.
fn parts_per_pixel(pass: &Pass, plane: &PlanePass) -> u32 {
    let Some(level) = plane.levels.first() else { return 1 };
    let slices = level.count.div_ceil(plane.every.max(1));
    let in_slice = level.grid.step.map(|step| pass.filter.width(step) + 1.0).element_product();
    let reads = in_slice * f64::from(slices) * num::count(pass.channels.len() as u64);
    let is_enough = |edge: u32| reads <= READS * f64::from(edge.pow(2));
    let is_all = |edge: u32| (edge + 1).pow(2) > slices;
    (1..PARTS).find(|&edge| is_enough(edge) || is_all(edge)).unwrap_or(PARTS)
}

/// The part of a pass in which something can be seen, or `None` if it is all background.
fn shown(pass: &Pass, sheet: &Sheet) -> Option<Rect> {
    if pass.channels.is_empty() {
        return None;
    }
    let sheet = Rect { min: UVec2::ZERO, size: sheet.size };
    let covered = match &pass.kind {
        // Where nothing has arrived, a slice shows that it is waiting. A volume does not.
        PassKind::Plane(plane) => plane.base.covered(pass.rect.size),
        PassKind::Volume(_) if pass.windows.is_empty() => return None,
        PassKind::Volume(volume) => volume.covered(pass.rect.size),
    };
    common(covered, sheet)
}

/// The part that two rectangles have in common, if there is any.
fn common(a: Rect, b: Rect) -> Option<Rect> {
    let min = a.min.max(b.min);
    let size = (a.min + a.size).min(b.min + b.size).saturating_sub(min);
    (size.min_element() > 0).then_some(Rect { min, size })
}

/// A program before the driver has seen it.
#[derive(Debug)]
struct Draft {
    variant: Variant,
    module: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
}

impl Draft {
    fn new(gpu: &Gpu, variant: Variant, groups: &[Option<&wgpu::BindGroupLayout>]) -> Self {
        let (_, pixel) = variant.entry_points();
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(pixel),
            source: wgpu::ShaderSource::Wgsl(variant.text().into()),
        });
        let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(pixel),
            bind_group_layouts: groups,
            ..Default::default()
        });
        Self { variant, module, layout }
    }

    fn compile(&self, gpu: &Gpu) -> wgpu::RenderPipeline {
        let (corners, pixel) = self.variant.entry_points();
        gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(pixel),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState {
                module: &self.module,
                entry_point: Some(corners),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.module,
                entry_point: Some(pixel),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(self.variant.yields().format().into())],
            }),
            multiview_mask: None,
            cache: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lens_core::{
        Axis, BrickShape, Convention, Space,
        glam::{DVec2, Vec2},
        view::{ChannelColor, Mixing, Projection},
    };
    use lens_plan::{
        frame::{Channel, Filter, PlaneGrid, PlaneLevel},
        pacing::Quality,
    };

    /// A slab whose pixels are `step` samples wide.
    fn slab(step: f64, slices: u32, channels: usize) -> Pass {
        let grid =
            PlaneGrid { corner: DVec2::ZERO, step: DVec2::splat(step), size: UVec2::splat(1000) };
        let level = PlaneLevel { grid, first: 0, count: slices, ends: Vec2::ONE };
        let color = ChannelColor::Solid(Rgb::WHITE);
        let channel = Channel {
            zero: [0.0; 2],
            gain: 1.0,
            exponent: 1.0,
            invert: false,
            color,
            marks: false,
            compares: false,
        };
        Pass {
            id: 1,
            rect: Rect { min: UVec2::ZERO, size: UVec2::splat(100) },
            background: Rgb::WHITE,
            pending: Rgb::WHITE,
            brick: BrickShape::planar(Axis::Z),
            windows: Vec::new(),
            pages: Vec::new(),
            channels: vec![channel; channels],
            mixing: Mixing::Add,
            labels: false,
            no_data: None,
            filter: Filter::Linear,
            kind: PassKind::Plane(PlanePass {
                layout: Space::default().layout(Axis::Z, Convention::AsStored),
                base: grid,
                levels: vec![level],
                projection: Projection::Maximum,
                every: 1,
            }),
        }
    }

    #[test]
    fn a_thick_slab_is_divided_until_no_pixel_reads_much() {
        let parts = |pass: &Pass| rays_per_pixel(pass, VoxelType::U8);
        // What people look at most is drawn as a whole.
        assert_eq!(parts(&slab(1.0, 1, 8)), 1);
        assert_eq!(parts(&slab(0.2, 20, 4)), 1);
        // Twenty samples along each edge, and hundreds of slices.
        assert_eq!(parts(&slab(20.0, 40, 1)), 6);
        assert_eq!(parts(&slab(20.0, 500, 1)), 16);
        // A part has at least one slice.
        assert_eq!(parts(&slab(300.0, 1, 1)), 1);
        assert_eq!(parts(&slab(300.0, 5, 1)), 2);
        // A preview has little to read, and of labels only one slice is shown.
        let preview = Quality { resolution: 0.5, stride: 2.0, is_preview: true };
        assert_eq!(parts(&preview.apply(&slab(20.0, 500, 1))), 1);
        assert_eq!(rays_per_pixel(&slab(20.0, 500, 1), VoxelType::U32), 1);
        assert_eq!(parts(&Pass { labels: true, ..slab(20.0, 500, 1) }), 1);
    }
}
