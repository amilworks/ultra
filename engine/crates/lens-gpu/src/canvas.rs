//! Puts the pictures of all viewports on the canvas, and lines over them.

use bytemuck::{Pod, Zeroable};
use lens_core::{color::Rgb, glam::UVec2};
use lens_plan::frame::{Frame, Ground, Line, Rect};

use crate::{Gpu, picture::Sheet};

/// A picture and where it goes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Placed<'a> {
    pub(crate) rect: Rect,
    pub(crate) sheet: &'a Sheet,
}

/// What the pictures are put on.
#[derive(Clone, Copy, Debug)]
pub struct Target<'a> {
    /// The texture.
    pub view: &'a wgpu::TextureView,
    /// Its format. One without sRGB conversion.
    pub format: wgpu::TextureFormat,
    /// Its size in pixels.
    pub size: UVec2,
}

#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Place {
    corner: [f32; 2],
    scale: [f32; 2],
    size: [f32; 2],
    canvas: [f32; 2],
}

#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct LineInstance {
    ends: [f32; 4],
    color: [f32; 4],
    clip: [f32; 4],
    width: f32,
}

impl LineInstance {
    fn new(line: &Line) -> Self {
        let clip = (line.clip.min.as_vec2(), (line.clip.min + line.clip.size).as_vec2());
        Self {
            ends: [line.from.x, line.from.y, line.to.x, line.to.y],
            color: color(line.color, line.opacity),
            clip: [clip.0.x, clip.0.y, clip.1.x, clip.1.y],
            width: line.width,
        }
    }

    /// A line as wide as the viewport is high.
    fn filling(ground: &Ground) -> Self {
        let (min, max) =
            (ground.rect.min.as_vec2(), (ground.rect.min + ground.rect.size).as_vec2());
        let middle = min.midpoint(max).y;
        Self {
            ends: [min.x, middle, max.x, middle],
            color: color(ground.color, 1.0),
            clip: [min.x, min.y, max.x, max.y],
            width: max.y - min.y,
        }
    }
}

fn color(Rgb(channels): Rgb, opacity: f32) -> [f32; 4] {
    let [r, g, b] = channels.map(|c| f32::from(c) / 255.0);
    [r, g, b, opacity]
}

const LINE_ATTRIBUTES: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32];

#[derive(Debug)]
struct Pipelines {
    format: wgpu::TextureFormat,
    picture: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
}

/// Draws the canvas.
#[derive(Debug)]
pub(crate) struct Canvas {
    module: wgpu::ShaderModule,
    place_layout: wgpu::BindGroupLayout,
    picture_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// For each format that was drawn to: that of the screen, and that of pictures to keep.
    pipelines: Vec<Pipelines>,
}

impl Canvas {
    pub(crate) fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("canvas"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/canvas.wgsl").into()),
        });
        let place_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("place"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let picture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("picture"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("smooth"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { module, place_layout, picture_layout, sampler, pipelines: Vec::new() }
    }

    fn build(&self, gpu: &Gpu, format: wgpu::TextureFormat) -> Pipelines {
        let device = &gpu.device;
        let layout = |label, groups: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: groups,
                ..Default::default()
            })
        };
        let picture = layout("picture", &[Some(&self.place_layout), Some(&self.picture_layout)]);
        let lines = layout("lines", &[Some(&self.place_layout)]);
        let pipeline = |layout, vertex, fragment, buffers: &[_], topology, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fragment),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &self.module,
                    entry_point: Some(vertex),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState { topology, ..Default::default() },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.module,
                    entry_point: Some(fragment),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        // The canvas is opaque, so its alpha stays 1.
        let over = wgpu::BlendState {
            color: wgpu::BlendState::ALPHA_BLENDING.color,
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        Pipelines {
            format,
            picture: pipeline(
                &picture,
                "everywhere",
                "picture_pixel",
                &[],
                wgpu::PrimitiveTopology::TriangleList,
                None,
            ),
            line: pipeline(
                &lines,
                "line_corner",
                "line_pixel",
                &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<LineInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &LINE_ATTRIBUTES,
                })],
                wgpu::PrimitiveTopology::TriangleStrip,
                Some(over),
            ),
        }
    }

    /// Fills the target: the viewports, the pictures that there are, and the lines.
    pub(crate) fn draw(
        &mut self,
        gpu: &Gpu,
        target: Target<'_>,
        frame: &Frame,
        pictures: &[Placed<'_>],
    ) {
        let is_known = |pipelines: &&Pipelines| pipelines.format == target.format;
        if self.pipelines.iter().find(is_known).is_none() {
            let new = self.build(gpu, target.format);
            self.pipelines.push(new);
        }
        let Some(pipelines) = self.pipelines.iter().find(is_known) else { return };

        // One place per picture, and one for the lines.
        let canvas = target.size.as_vec2().to_array();
        let stride = gpu.device.limits().min_uniform_buffer_offset_alignment as usize;
        let stride = size_of::<Place>().next_multiple_of(stride.max(1));
        let mut places = Vec::new();
        let mut push = |place: Place| {
            places.extend_from_slice(bytemuck::bytes_of(&place));
            places.resize(places.len().next_multiple_of(stride), 0);
        };
        for Placed { rect, sheet } in pictures {
            let size = sheet.size.as_vec2();
            push(Place {
                corner: rect.min.as_vec2().to_array(),
                scale: (size / rect.size.max(UVec2::ONE).as_vec2()).to_array(),
                size: size.to_array(),
                canvas,
            });
        }
        push(Place { canvas, ..Place::zeroed() });
        let places = filled_buffer(gpu, "places", wgpu::BufferUsages::UNIFORM, &places);
        let place_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("place"),
            layout: &self.place_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &places,
                    offset: 0,
                    size: wgpu::BufferSize::new(size_of::<Place>() as u64),
                }),
            }],
        });
        let offset = |index: usize| u32::try_from(index * stride).unwrap_or(0);

        let grounds = frame.grounds.iter().map(LineInstance::filling);
        let lines: Vec<LineInstance> =
            grounds.chain(frame.lines.iter().map(LineInstance::new)).collect();
        let instances =
            filled_buffer(gpu, "lines", wgpu::BufferUsages::VERTEX, bytemuck::cast_slice(&lines));
        let draw_lines = |pass: &mut wgpu::RenderPass<'_>, first: usize, end: usize| {
            let (Ok(first), Ok(end)) = (u32::try_from(first), u32::try_from(end)) else { return };
            if first < end {
                pass.set_pipeline(&pipelines.line);
                pass.set_bind_group(0, &place_group, &[offset(pictures.len())]);
                pass.set_vertex_buffer(0, instances.slice(..));
                pass.set_scissor_rect(0, 0, target.size.x, target.size.y);
                pass.draw(0..4, first..end);
            }
        };

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("canvas") });
        {
            let [r, g, b] = frame.background.unit();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("canvas"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            draw_lines(&mut pass, 0, frame.grounds.len());
            for (index, Placed { rect, sheet }) in pictures.iter().enumerate() {
                let max = (rect.min + rect.size).min(target.size);
                let size = max.saturating_sub(rect.min);
                if size.min_element() == 0 {
                    continue;
                }
                let picture = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("picture"),
                    layout: &self.picture_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&sheet.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                });
                pass.set_pipeline(&pipelines.picture);
                pass.set_bind_group(0, &place_group, &[offset(index)]);
                pass.set_bind_group(1, &picture, &[]);
                pass.set_scissor_rect(rect.min.x, rect.min.y, size.x, size.y);
                pass.draw(0..3, 0..1);
            }
            draw_lines(&mut pass, frame.grounds.len(), lines.len());
            // With WebGL2, wgpu now copies the whole to the canvas, and the copy obeys the last
            // rectangle.
            pass.set_scissor_rect(0, 0, target.size.x, target.size.y);
        }
        gpu.queue.submit([encoder.finish()]);
        // There are new ones for every refresh, and a browser would keep them for a while.
        places.destroy();
        instances.destroy();
    }
}

/// A buffer with this content.
pub(crate) fn filled_buffer(
    gpu: &Gpu,
    label: &str,
    usage: wgpu::BufferUsages,
    content: &[u8],
) -> wgpu::Buffer {
    let size = content.len().next_multiple_of(4).max(16);
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&buffer, 0, content);
    buffer
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{gpu, read, sheet};
    use lens_core::{
        glam::{Vec2, uvec2},
        picture::Picture,
    };

    const BACKGROUND: Rgb = Rgb([9, 17, 33]);

    fn draw(size: UVec2, pictures: &[(Rect, &Picture)], lines: &[Line]) -> Picture {
        draw_over(&[], size, pictures, lines)
    }

    fn draw_over(
        grounds: &[Ground],
        size: UVec2,
        pictures: &[(Rect, &Picture)],
        lines: &[Line],
    ) -> Picture {
        let gpu = gpu();
        let sheets: Vec<_> = pictures.iter().map(|(rect, p)| (*rect, sheet(&gpu, p))).collect();
        let placed: Vec<_> =
            sheets.iter().map(|(rect, sheet)| Placed { rect: *rect, sheet }).collect();
        let out = Sheet::canvas(&gpu, size);
        let target = Target { view: &out.view, format: Sheet::CANVAS, size };
        let frame = Frame {
            size,
            background: BACKGROUND,
            grounds: grounds.to_vec(),
            passes: Vec::new(),
            lines: lines.to_vec(),
        };
        Canvas::new(&gpu).draw(&gpu, target, &frame, &placed);
        read(&gpu, &out)
    }

    fn rect(x: u32, y: u32, width: u32, height: u32) -> Rect {
        Rect { min: uvec2(x, y), size: uvec2(width, height) }
    }

    /// The screen of a Mac has another format than a picture to keep.
    #[test]
    fn programs_stay_when_the_format_changes_and_changes_back() {
        let gpu = gpu();
        let mut canvas = Canvas::new(&gpu);
        let size = uvec2(4, 4);
        let frame = Frame { size, background: BACKGROUND, ..Frame::default() };
        for _ in 0..3 {
            for format in [wgpu::TextureFormat::Bgra8Unorm, Sheet::CANVAS] {
                let out = Sheet::with(&gpu, size, format, wgpu::TextureUsages::COPY_SRC);
                canvas.draw(&gpu, Target { view: &out.view, format, size }, &frame, &[]);
            }
        }
        assert_eq!(canvas.pipelines.len(), 2);
    }

    fn noise(size: UVec2, seed: u32) -> Picture {
        Picture::paint(size, |p| {
            let [a, b, c, _] =
                (p.x * 7919 + p.y * 104_729 + seed).wrapping_mul(2_654_435_761).to_le_bytes();
            Rgb([a, b, c])
        })
    }

    #[test]
    fn pictures_are_copied_exactly_to_their_places() {
        let (a, b) = (noise(uvec2(13, 7), 1), noise(uvec2(5, 11), 2));
        let places = [(rect(2, 3, 13, 7), &a), (rect(16, 0, 5, 11), &b)];
        let canvas = draw(uvec2(30, 12), &places, &[]);
        let mut expected = Picture::new(uvec2(30, 12), BACKGROUND);
        expected = Picture::paint(expected.size(), |p| {
            for (rect, picture) in places {
                let q = p.wrapping_sub(rect.min);
                if let Some([r, g, b, _]) = picture.get(q.x, q.y) {
                    return Rgb([r, g, b]);
                }
            }
            BACKGROUND
        });
        assert_eq!(canvas, expected);
    }

    /// Somebody who opens the volume on its dark ground sees no flash of the colour around it.
    #[test]
    fn a_viewport_without_a_picture_has_its_own_colour() {
        let picture = noise(uvec2(6, 9), 4);
        let grounds = [(rect(1, 0, 6, 9), [200, 100, 50]), (rect(9, 2, 3999, 7), [7, 8, 9])]
            .map(|(rect, color)| Ground { rect, color: Rgb(color) });
        let size = uvec2(4006, 9);
        let canvas = draw_over(&grounds, size, &[(grounds[0].rect, &picture)], &[]);
        let expected = Picture::paint(size, |p| match (p.x, p.y) {
            (1..7, _) => {
                let [r, g, b, _] = picture.get(p.x - 1, p.y).unwrap();
                Rgb([r, g, b])
            }
            (9..4008, 2..9) => Rgb([7, 8, 9]),
            _ => BACKGROUND,
        });
        assert_eq!(canvas, expected);
    }

    #[test]
    fn previews_are_enlarged_without_a_shift() {
        // Brightness follows the position, so a shift would show as a difference.
        let small = Picture::paint(uvec2(20, 10), |p| {
            Rgb([u8::try_from(p.x * 10 + 5).unwrap(), u8::try_from(p.y * 20 + 10).unwrap(), 0])
        });
        let canvas = draw(uvec2(80, 40), &[(rect(0, 0, 80, 40), &small)], &[]);
        for y in 4..36 {
            for x in 4..76 {
                let [r, g, ..] = canvas.get(x, y).unwrap();
                let expected = [(x * 5 + 2) / 2, (y * 10 + 5) / 2];
                assert!(u32::from(r).abs_diff(expected[0]) <= 1, "{r} at {x}");
                assert!(u32::from(g).abs_diff(expected[1]) <= 1, "{g} at {y}");
            }
        }
    }

    #[test]
    fn lines_cover_the_pixels_they_name() {
        let line = Line {
            from: Vec2::new(0.0, 4.5),
            to: Vec2::new(20.0, 4.5),
            width: 1.0,
            color: Rgb([255, 0, 0]),
            opacity: 1.0,
            clip: rect(3, 0, 10, 10),
        };
        let half =
            Line { from: Vec2::new(6.5, 0.0), to: Vec2::new(6.5, 10.0), opacity: 0.5, ..line };
        let canvas = draw(uvec2(20, 10), &[], &[line, half]);
        for y in 0..10 {
            for x in 0..20 {
                let expected = match (x, y) {
                    (3..13, 4) => [255, 0, 0, 255],
                    (6, _) => [132, 9, 17, 255],
                    _ => [9, 17, 33, 255],
                };
                let found = canvas.get(x, y).unwrap();
                let far = found.iter().zip(expected).any(|(a, b): (&u8, u8)| a.abs_diff(b) > 1);
                assert!(!far, "({x}, {y}) is {found:?}, not {expected:?}");
            }
        }
    }

    #[test]
    fn a_viewport_may_reach_over_the_edge_of_the_canvas() {
        let picture = noise(uvec2(12, 12), 3);
        let canvas = draw(uvec2(8, 8), &[(rect(4, 4, 12, 12), &picture)], &[]);
        assert_eq!(canvas.get(7, 7), picture.get(3, 3));
        assert_eq!(canvas.get(3, 3), Some([9, 17, 33, 255]));
    }
}
