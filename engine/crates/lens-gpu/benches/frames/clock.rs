//! Measures how long the GPU is busy, although it changes its clock all the time and other
//! programs use it too.
//!
//! The yardstick is the plainest renderer there is: one texture that holds the whole volume,
//! the GPU's own filter, one sample per layer, no light, and nothing left out. It is drawn in
//! turns with what is measured, and for about as long, so that both are disturbed alike.

use std::time::Instant;

use lens_core::glam::{DVec2, UVec2, Vec3, Vec4};
use lens_gpu::Gpu;
use lens_plan::frame::VolumePass;

use crate::volumes::{EDGE, Volume};

const YARDSTICK: &str = "
struct Rays { origin: vec4f, right: vec4f, down: vec4f, step: vec4f }
@group(0) @binding(0) var<uniform> rays: Rays;
@group(0) @binding(1) var volume: texture_3d<f32>;
@group(0) @binding(2) var linear: sampler;
@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}
@fragment fn fragment(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let origin = rays.origin.xyz + at.x * rays.right.xyz + at.y * rays.down.xyz;
  let size = vec3f(textureDimensions(volume));
  let a = (vec3f(-0.5) - origin) / rays.step.xyz;
  let b = (size - 0.5 - origin) / rays.step.xyz;
  let near = min(a, b);
  let far = max(a, b);
  let last = i32(floor(min(far.x, min(far.y, far.z))));
  var largest = 0.0;
  for (var i = i32(ceil(max(near.x, max(near.y, near.z)))); i <= last; i += 1) {
    let place = (origin + f32(i) * rays.step.xyz + 0.5) / size;
    largest = max(largest, dot(textureSampleLevel(volume, linear, place, 0.0).rg, vec2f(255.0, 65280.0)));
  }
  return vec4f(largest / 65535.0);
}";

pub(crate) struct Clock {
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
    target: wgpu::TextureView,
    /// Milliseconds that the yardstick takes when nothing disturbs it.
    pub(crate) best: f64,
}

/// A time in yardsticks.
#[derive(Clone, Copy)]
pub(crate) struct Time {
    pub(crate) middle: f64,
    /// A quarter of the turns took less than the first, and a quarter more than the second.
    pub(crate) range: [f64; 2],
}

impl Clock {
    /// `pass` has the rays, in samples of `volume`.
    pub(crate) fn new(gpu: &Gpu, size: UVec2, volume: &Volume, pass: &VolumePass) -> Self {
        let device = &gpu.device;
        let texture = |edges: [u32; 3], dimension, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("yardstick"),
                size: wgpu::Extent3d {
                    width: edges[0],
                    height: edges[1],
                    depth_or_array_layers: edges[2],
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension,
                format,
                usage,
                texture_binding_view_dimension: None,
                view_formats: &[],
            })
        };
        let data = texture(
            [EDGE; 3],
            wgpu::TextureDimension::D3,
            wgpu::TextureFormat::Rg8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        gpu.queue.write_texture(
            data.as_image_copy(),
            bytemuck::cast_slice(volume.samples()),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(EDGE * 2),
                rows_per_image: Some(EDGE),
            },
            data.size(),
        );
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let target = texture(
            [size.x, size.y, 1],
            wgpu::TextureDimension::D2,
            format,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );

        let rays = &pass.rays;
        let along = rays.direction.abs().max_element();
        let (origin, _) = rays.at(DVec2::ZERO);
        let numbers: [Vec4; 4] = [origin, rays.origin_du, rays.origin_dv, rays.direction / along]
            .map(|v| -> Vec3 { v.as_vec3() })
            .map(|v| v.extend(0.0));
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("yardstick"),
            size: size_of_val(&numbers) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&numbers));

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("yardstick"),
            source: wgpu::ShaderSource::Wgsl(YARDSTICK.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("yardstick"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fragment"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..<_>::default()
        });
        let data = data.create_view(&<_>::default());
        let resources = [
            uniform.as_entire_binding(),
            wgpu::BindingResource::TextureView(&data),
            wgpu::BindingResource::Sampler(&sampler),
        ];
        let entries: Vec<_> = (0..)
            .zip(resources)
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("yardstick"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let target = target.create_view(&<_>::default());
        let mut clock = Self { pipeline, group, target, best: f64::INFINITY };
        clock.best = (0..80).map(|_| clock.yardsticks(gpu, 2)).fold(f64::INFINITY, f64::min);
        clock
    }

    /// The time of one of several yardsticks in a row.
    fn yardsticks(&self, gpu: &Gpu, count: usize) -> f64 {
        let start = Instant::now();
        (0..count).for_each(|_| self.yardstick(gpu));
        finish(gpu);
        milliseconds(start) / count as f64
    }

    fn yardstick(&self, gpu: &Gpu) {
        let mut encoder = gpu.device.create_command_encoder(&<_>::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..<_>::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
    }

    /// Times one drawing. `draw` submits it and does not wait.
    pub(crate) fn measure(&self, gpu: &Gpu, mut draw: impl FnMut()) -> Time {
        let mut draws = |count: usize| {
            let start = Instant::now();
            (0..count).for_each(|_| draw());
            finish(gpu);
            milliseconds(start) / count as f64
        };
        // The first one compiles, and the second shows how many are worth a turn.
        draws(1);
        let one = draws(1);
        let count = (30.0 / one).ceil().clamp(1.0, 12.0) as usize;
        let yards = (one * count as f64 / self.best / 2.0).ceil().clamp(2.0, 20.0) as usize;
        let mut times: Vec<f64> = (0..13)
            .map(|_| {
                let before = self.yardsticks(gpu, yards);
                let time = draws(count);
                let after = self.yardsticks(gpu, yards);
                time / ((before + after) / 2.0)
            })
            .collect();
        times.sort_by(f64::total_cmp);
        let at = |part: usize| times[times.len() * part / 4];
        Time { middle: at(2), range: [at(1), at(3)] }
    }
}

fn finish(gpu: &Gpu) {
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

fn milliseconds(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}
