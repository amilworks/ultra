//! What a viewport's shader reads besides the bricks.

use lens_core::{
    color::{ColorMap, LABEL_COLORS},
    view::ChannelColor,
};
use lens_plan::frame::Pass;

use super::uniforms::{CHANNELS, Kind, Part, Picture, shows_labels, uniforms};
use crate::{Gpu, atlas::Atlas, texture::Texture};

/// Texels in a row of a table, and rows in one of its layers. The shaders know it too. Every GPU
/// has 3D textures with edges as long as this, so a table has room for 2^24 texels.
const EDGE: u32 = 256;

/// The uniforms and tables of one viewport. Each has its own, so that a picture that is
/// drawn piece by piece finds them unchanged while others are drawn.
#[derive(Debug)]
pub(crate) struct Inputs {
    picture: wgpu::Buffer,
    kind: wgpu::Buffer,
    pages: Table,
    tables: Table,
    /// The rows of `tables`, one for each channel.
    colors: Vec<Colors>,
    group: Option<wgpu::BindGroup>,
}

impl Inputs {
    pub(crate) fn new(gpu: &Gpu) -> Self {
        let uniform = |label, size: usize| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let channels = u32::try_from(CHANNELS).unwrap_or(8);
        Self {
            picture: uniform("picture", size_of::<Picture>()),
            kind: uniform("view", Kind::SIZE),
            pages: Table::new(gpu, "pages", wgpu::TextureFormat::Rg32Float, 1),
            tables: Table::new(gpu, "colours", wgpu::TextureFormat::Rgba8Unorm, channels),
            colors: Vec::new(),
            group: None,
        }
    }

    /// The texture with the bricks has been replaced.
    pub(crate) fn forget_atlas(&mut self) {
        self.group = None;
    }

    /// Copies everything about a pass to the GPU that is not there yet, and returns what a
    /// program binds.
    pub(crate) fn write(
        &mut self,
        gpu: &Gpu,
        pass: &Pass,
        part: Part,
        atlas: &Atlas,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> &wgpu::BindGroup {
        let (picture, kind) = uniforms(pass, part, atlas.voxel, atlas.size);
        gpu.queue.write_buffer(&self.picture, 0, bytemuck::bytes_of(&picture));
        gpu.queue.write_buffer(&self.kind, 0, kind.bytes());

        let labels = shows_labels(pass, atlas.voxel);
        let colors = pass.channels.iter().take(CHANNELS).map(|channel| match channel.color {
            _ if labels => Colors::OfLabels,
            ChannelColor::Map(map) => Colors::Of(map),
            // Its row is not read.
            ChannelColor::Solid(_) => Colors::Of(ColorMap::Gray),
        });
        if !colors.clone().eq(self.colors.iter().copied()) {
            self.colors = colors.collect();
            let texels: Vec<u8> = self
                .colors
                .iter()
                .flat_map(|colors| colors.table())
                .flat_map(|[r, g, b]| [r, g, b, 255])
                .collect();
            self.tables.write(gpu, &texels, |_| {});
        }
        if self.pages.write(gpu, bytemuck::cast_slice(&pass.pages), store_entries) {
            self.group = None;
        }

        let Self { picture, kind, pages, tables, group, .. } = self;
        group.get_or_insert_with(|| {
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let texture = |view| wgpu::BindingResource::TextureView(view);
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pass"),
                layout,
                entries: &[
                    entry(0, picture.as_entire_binding()),
                    entry(1, kind.as_entire_binding()),
                    entry(2, texture(&atlas.samples)),
                    entry(3, texture(&atlas.ranges)),
                    entry(4, texture(&pages.view)),
                    entry(5, texture(&tables.view)),
                    entry(6, wgpu::BindingResource::Sampler(sampler)),
                ],
            })
        })
    }
}

/// The colours in one row of a table, or in two for labels, of which only one channel is shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Colors {
    Of(ColorMap),
    OfLabels,
}

impl Colors {
    fn table(self) -> Vec<[u8; 3]> {
        match self {
            Self::Of(map) => map.table().to_vec(),
            Self::OfLabels => LABEL_COLORS.to_vec(),
        }
    }
}

/// Turns page entries into what the shaders read: two floats, because all their textures are of
/// one type (`picture.wgsl`). A float holds whole numbers below 2^24 exactly. The first one takes
/// the 16 bits that the first half of an entry uses, and the highest 8 of the other half.
fn store_entries(bytes: &mut [u8]) {
    let (entries, _) = bytes.as_chunks_mut::<8>();
    for entry in entries {
        let [a, b, _, _, c, d, e, f] = *entry;
        *entry = bytemuck::cast([[a, b, f], [c, d, e]].map(|[low, middle, high]| {
            f32::from(u16::from_le_bytes([low, middle])) + 65536.0 * f32::from(high)
        }));
    }
}

/// Numbers in a texture. Only the rows that change are copied.
#[derive(Debug)]
struct Table {
    label: &'static str,
    texture: Texture,
    view: wgpu::TextureView,
    /// What was written, before it was stored.
    content: Vec<u8>,
}

impl Table {
    fn new(gpu: &Gpu, label: &'static str, format: wgpu::TextureFormat, rows: u32) -> Self {
        let size = wgpu::Extent3d {
            width: EDGE,
            height: rows.min(EDGE),
            depth_or_array_layers: rows.div_ceil(EDGE),
        };
        let description = wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        let texture = Texture::new(gpu, &description);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self { label, texture, view, content: Vec::new() }
    }

    fn row_bytes(&self) -> usize {
        let texel = self.texture.format().block_copy_size(None).unwrap_or(4);
        EDGE as usize * texel as usize
    }

    fn rows(&self) -> u32 {
        self.texture.height() * self.texture.depth_or_array_layers()
    }

    /// Makes `content` the first texels of the texture, in the form that `store` gives them.
    /// Returns `true` if that needed a larger texture, which then has to be bound instead of the
    /// old one.
    fn write(&mut self, gpu: &Gpu, content: &[u8], store: fn(&mut [u8])) -> bool {
        let row = self.row_bytes();
        // What does not fit into the largest texture is left out. Its bricks are then not
        // found, as if they had not arrived.
        let limit = EDGE * EDGE;
        let rows = u32::try_from(content.len().div_ceil(row)).unwrap_or(limit).min(limit);
        let grows = rows > self.rows();
        if grows {
            *self = Self::new(gpu, self.label, self.texture.format(), rows.next_power_of_two());
        }

        let wanted = &content[..content.len().min(rows as usize * row)];
        let same = |index: usize| {
            let there = self.content.chunks(row).nth(index);
            there.is_some() && there == wanted.chunks(row).nth(index)
        };
        // Runs of rows that differ, each within one layer.
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for index in (0..rows as usize).filter(|index| !same(*index)) {
            match runs.last_mut() {
                Some((_, end)) if *end == index && index % EDGE as usize != 0 => *end += 1,
                _ => runs.push((index, index + 1)),
            }
        }
        for (first, end) in runs {
            let mut bytes: Vec<u8> =
                wanted.iter().copied().skip(first * row).take((end - first) * row).collect();
            bytes.resize((end - first) * row, 0);
            store(&mut bytes);
            self.copy(gpu, first, end, &bytes);
        }
        self.content.clear();
        self.content.extend_from_slice(wanted);
        grows
    }

    fn copy(&self, gpu: &Gpu, first: usize, end: usize, bytes: &[u8]) {
        let row = u32::try_from(self.row_bytes()).ok();
        let (Ok(first), Ok(rows)) = (u32::try_from(first), u32::try_from(end - first)) else {
            return;
        };
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: first % EDGE, z: first / EDGE },
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: row, rows_per_image: None },
            wgpu::Extent3d { width: EDGE, height: rows, depth_or_array_layers: 1 },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lens_core::glam::uvec3;
    use lens_plan::frame::{AtlasSpec, PageEntry};

    /// What `page_of` in `picture.wgsl` makes of two stored floats.
    fn read_back([x, y]: [f32; 2]) -> [u32; 2] {
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "whole")]
        let [x, y] = [x as u32, y as u32];
        [x & 0xffff, y | ((x << 8) & 0xff00_0000)]
    }

    #[test]
    fn floats_hold_every_bit_of_a_page_entry() {
        let last = uvec3(AtlasSpec::MAX_EDGE - 4, AtlasSpec::MAX_EDGE - 4, AtlasSpec::MAX_EDGE - 1);
        let mut entries = vec![PageEntry::UNMAPPED, PageEntry::MISSING];
        entries.extend(
            [uvec3(0, 0, 0), uvec3(4, 252, 63), last].map(|at| PageEntry::resident(at, 200)),
        );
        let values =
            [0.0, -0.0, 1.0, -1000.5, 65535.0, f32::MAX, f32::MIN, f32::MIN_POSITIVE, 1e-40];
        entries.extend(values.map(|value| PageEntry::constant(value, 255)));
        entries.extend([0, 1, 0xff_ffff, 0x100_0000, u32::MAX].map(PageEntry::constant_label));

        let mut bytes = bytemuck::cast_slice::<_, u8>(&entries).to_vec();
        store_entries(&mut bytes);
        let stored: &[[f32; 2]] = bytemuck::cast_slice(&bytes);
        assert_eq!(stored.len(), entries.len());
        for (entry, floats) in entries.iter().zip(stored) {
            assert_eq!(read_back(*floats), bytemuck::cast::<_, [u32; 2]>(*entry), "{entry:?}");
        }
        // What was never written is not there.
        assert_eq!(stored[0], [0.0; 2]);
    }
}
