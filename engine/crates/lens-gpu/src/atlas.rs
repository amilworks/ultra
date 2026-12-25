//! Bricks in GPU memory: one large texture for the samples and a small one for the ranges of
//! their cells.

use lens_core::{BrickShape, VoxelType, cells, glam::UVec3};
use lens_plan::frame::AtlasSpec;

use crate::{Gpu, Interface, texture::Texture};

/// The textures that hold the bricks.
#[derive(Debug)]
pub(crate) struct Atlas {
    /// The samples, in the format that [`samples`] gives.
    pub(crate) samples: wgpu::TextureView,
    /// The smallest and largest code of every cell, in the format that [`ranges`] gives. The
    /// cell of the sample at `p` is at `p / 8`. Only volumes use it.
    pub(crate) ranges: wgpu::TextureView,
    /// The type of the samples.
    pub(crate) voxel: VoxelType,
    /// Samples along each axis of the texture.
    pub(crate) size: UVec3,
    textures: [Texture; 2],
}

/// How samples of a type are stored.
///
/// The formats are those that every GPU can read, and filter except for `F32`:
///
/// - `U16` is split into its low and high byte. Filtering both and putting them together
///   afterwards is the same as filtering the number, because both are linear.
/// - `I16` is stored the same way with its sign bit flipped, so that it rises evenly from
///   the smallest to the largest number.
/// - `U32` holds labels, which are never filtered.
pub(crate) const fn samples(voxel: VoxelType) -> wgpu::TextureFormat {
    match voxel {
        VoxelType::U8 => wgpu::TextureFormat::R8Unorm,
        VoxelType::U16 | VoxelType::I16 => wgpu::TextureFormat::Rg8Unorm,
        VoxelType::U32 => wgpu::TextureFormat::Rgba8Unorm,
        VoxelType::F32 => wgpu::TextureFormat::R32Float,
    }
}

/// How the range of a cell is stored: the smallest code, then the largest, each in the format
/// of a sample. For 32-bit labels, both are 1 or 0: whether there is a label.
pub(crate) const fn ranges(voxel: VoxelType) -> wgpu::TextureFormat {
    match voxel {
        VoxelType::U8 | VoxelType::U32 => wgpu::TextureFormat::Rg8Unorm,
        VoxelType::U16 | VoxelType::I16 => wgpu::TextureFormat::Rgba8Unorm,
        VoxelType::F32 => wgpu::TextureFormat::Rg32Float,
    }
}

impl Atlas {
    pub(crate) fn new(gpu: &Gpu, spec: AtlasSpec) -> Self {
        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        // A browser empties a texture before it is used. It lets the GPU do that if the texture
        // can be drawn to. Otherwise it copies as many zeros from a buffer of the same size, for
        // which there is often no room.
        if gpu.caps().interface == Interface::WebGpu {
            usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
        }
        let texture = |label, size, format| {
            let description = wgpu::TextureDescriptor {
                label: Some(label),
                size: extent(size),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            };
            Texture::new(gpu, &description)
        };
        let size = spec.texture_size();
        let textures = [
            texture("bricks", size, samples(spec.voxel)),
            texture("cells", size / cells::EDGE, ranges(spec.voxel)),
        ];
        let [samples, ranges] =
            textures.each_ref().map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
        Self { samples, ranges, voxel: spec.voxel, size, textures }
    }

    /// Whether the GPU's own filter can read the samples.
    pub(crate) fn is_filterable(&self) -> bool {
        self.voxel != VoxelType::F32
    }

    /// Copies a brick to its place. `bytes` holds what a block has for it: its samples and the
    /// ranges of its cells. They are changed on the way. A brick that does not fit is ignored.
    pub(crate) fn write(&self, gpu: &Gpu, origin: UVec3, brick: BrickShape, bytes: &mut [u8]) {
        let size = brick.stored_size();
        let wanted = brick.bytes(self.voxel);
        if (origin + size).cmpgt(self.size).any() || bytes.len() as u64 != wanted {
            debug_assert!(false, "{} bytes for {wanted} at {origin}", bytes.len());
            return;
        }
        if self.voxel == VoxelType::I16 {
            let (pairs, _) = bytes.as_chunks_mut::<2>();
            for [_, high] in pairs {
                *high ^= 0x80;
            }
        }
        let [samples, ranges] = &self.textures;
        let sample_bytes = usize::try_from(brick.sample_bytes(self.voxel)).unwrap_or(usize::MAX);
        let (first, second) = bytes.split_at(sample_bytes.min(bytes.len()));
        copy(gpu, samples, origin, size, first);
        if let Some(grid) = cells::grid(brick) {
            copy(gpu, ranges, origin / cells::EDGE, grid, second);
        }
    }
}

fn copy(gpu: &Gpu, texture: &wgpu::Texture, origin: UVec3, size: UVec3, bytes: &[u8]) {
    let row = bytes.len() / (size.y * size.z).max(1) as usize;
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d { x: origin.x, y: origin.y, z: origin.z },
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: u32::try_from(row).ok(),
            rows_per_image: Some(size.y),
        },
        extent(size),
    );
}

const fn extent(size: UVec3) -> wgpu::Extent3d {
    wgpu::Extent3d { width: size.x, height: size.y, depth_or_array_layers: size.z }
}
