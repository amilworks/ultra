//! Pixels with several rays, or with many slices of a slab.
//!
//! A GPU computes pixels side by side, and gives up on one that takes too long. So no pixel
//! does the work of many rays: every ray is a pixel of a tile, and a second program then makes
//! pixels out of them. The slices of a thick slab are divided in the same way.

use lens_core::glam::UVec2;
use lens_plan::frame::Rect;

use crate::{Gpu, picture::Sheet, texture::Texture};

/// What rays leave behind for the second program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Yield {
    /// Their colours, which are averaged.
    Colors,
    /// For each channel a value, and how much it counts. The channels get their colours when
    /// the rays are together.
    Values,
}

impl Yield {
    pub(crate) const fn format(self) -> wgpu::TextureFormat {
        match self {
            Self::Colors => Sheet::FORMAT,
            // Floats, but not every GPU can draw to a texture of floats.
            Self::Values => wgpu::TextureFormat::Rg32Uint,
        }
    }

    /// How the second program reads the tile.
    pub(crate) fn layout(self, gpu: &Gpu) -> wgpu::BindGroupLayout {
        let (sample_type, view_dimension) = match self {
            Self::Colors => (
                wgpu::TextureSampleType::Float { filterable: false },
                wgpu::TextureViewDimension::D2,
            ),
            Self::Values => (wgpu::TextureSampleType::Uint, wgpu::TextureViewDimension::D2Array),
        };
        gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rays"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false },
                count: None,
            }],
        })
    }
}

/// Memory for rays.
#[derive(Debug)]
pub(crate) struct Tile {
    /// To draw to: one layer for colours, or one for each channel.
    pub(crate) layers: Vec<wgpu::TextureView>,
    /// All of them, to read from.
    pub(crate) group: wgpu::BindGroup,
    /// Rays along an edge.
    edge: u32,
    /// Its memory ends with the tile.
    _texture: Texture,
}

impl Tile {
    /// `count` is the number of layers for values.
    pub(crate) fn new(
        gpu: &Gpu,
        yields: Yield,
        layout: &wgpu::BindGroupLayout,
        count: usize,
    ) -> Self {
        let (count, dimension) = match yields {
            Yield::Colors => (1, wgpu::TextureViewDimension::D2),
            // WebGL2 only knows a texture as an array if it has several layers.
            Yield::Values => (count.max(2), wgpu::TextureViewDimension::D2Array),
        };
        // Never more than 16 MiB.
        let edge = if count > 2 { 512 } else { 1024 };
        let layers = u32::try_from(count).unwrap_or(1);
        let description = wgpu::TextureDescriptor {
            label: Some("rays"),
            size: wgpu::Extent3d { width: edge, height: edge, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: yields.format(),
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        let texture = Texture::new(gpu, &description);
        let view = |dimension, first, count| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(dimension),
                base_array_layer: first,
                array_layer_count: Some(count),
                ..Default::default()
            })
        };
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rays"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view(dimension, 0, layers)),
            }],
        });
        let layers = (0..layers).map(|layer| view(wgpu::TextureViewDimension::D2, layer, 1));
        Self { layers: layers.collect(), group, edge, _texture: texture }
    }

    /// Cuts an area into pieces whose rays fit on the tile, with `count` of them along an edge
    /// of a pixel. With each comes the pixel whose rays lie in the corner of the tile.
    pub(crate) fn pieces(
        &self,
        area: Rect,
        count: u32,
    ) -> impl Iterator<Item = (UVec2, Rect)> + use<> {
        pieces(area, (self.edge / count.max(1)).max(1))
    }
}

/// Cuts an area along a grid of cells with this edge, and names the corner of each cell. The
/// grid is the same for every area: a ray is rounded from the corner, and must not depend on
/// where the pacer has cut the picture.
fn pieces(area: Rect, edge: u32) -> impl Iterator<Item = (UVec2, Rect)> {
    let end = area.min + area.size;
    let step = move |from: u32, to: u32| (from / edge * edge..to).step_by(edge as usize);
    step(area.min.y, end.y).flat_map(move |y| {
        step(area.min.x, end.x).map(move |x| {
            let corner = UVec2::new(x, y);
            let min = corner.max(area.min);
            (corner, Rect { min, size: (corner + edge).min(end) - min })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lens_core::glam::uvec2;

    #[test]
    fn pieces_cover_every_pixel_once() {
        for edge in [512, 341, 128, 64] {
            let area = Rect { min: uvec2(7, 11), size: uvec2(700, 390) };
            let mut hits = vec![0; 1000 * 500];
            for (corner, piece) in pieces(area, edge) {
                assert!((corner % edge == UVec2::ZERO) && piece.min.cmpge(corner).all());
                assert!((piece.min + piece.size).cmple(corner + edge).all());
                for y in piece.min.y..piece.min.y + piece.size.y {
                    for x in piece.min.x..piece.min.x + piece.size.x {
                        hits[(y * 1000 + x) as usize] += 1;
                    }
                }
            }
            let inside = |i: usize| {
                let (x, y) = (i % 1000, i / 1000);
                (7..707).contains(&x) && (11..401).contains(&y)
            };
            assert!(hits.iter().enumerate().all(|(i, n)| *n == i32::from(inside(i))));
        }
    }
}
