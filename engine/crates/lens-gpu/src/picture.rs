//! Pictures in GPU memory, and the way back.

use std::sync::mpsc::{self, Receiver};

use lens_core::{glam::UVec2, picture::Picture};

use crate::{Gpu, GpuError, texture::Texture};

/// A texture that can be drawn to and then shown, or read back. It holds sRGB code values,
/// and nothing converts them.
#[derive(Debug)]
pub(crate) struct Sheet {
    pub(crate) view: wgpu::TextureView,
    pub(crate) size: UVec2,
    texture: Texture,
}

impl Sheet {
    /// What programs draw. It has more than 8 bits, so that rays can be averaged.
    pub(crate) const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgb10a2Unorm;
    /// A canvas that is read back.
    pub(crate) const CANVAS: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    /// For the picture of a viewport.
    pub(crate) fn new(gpu: &Gpu, size: UVec2) -> Self {
        Self::with(gpu, size, Self::FORMAT, wgpu::TextureUsages::TEXTURE_BINDING)
    }

    /// For a canvas that is not on a screen.
    pub(crate) fn canvas(gpu: &Gpu, size: UVec2) -> Self {
        Self::with(gpu, size, Self::CANVAS, wgpu::TextureUsages::COPY_SRC)
    }

    pub(crate) fn with(
        gpu: &Gpu,
        size: UVec2,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Self {
        let size = size.max(UVec2::ONE);
        let description = wgpu::TextureDescriptor {
            label: Some("picture"),
            size: wgpu::Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | usage
                | if cfg!(test) {
                    wgpu::TextureUsages::COPY_DST
                } else {
                    wgpu::TextureUsages::empty()
                },
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        let texture = Texture::new(gpu, &description);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self { view, size, texture }
    }

    /// Replaces the content.
    #[cfg(test)]
    pub(crate) fn fill(&self, gpu: &Gpu, picture: &Picture) {
        let texels: Vec<u32> = match self.texture.format() {
            Self::FORMAT => {
                let wide = |c: u8| (u32::from(c) * 1023 + 127) / 255;
                let pack =
                    |[r, g, b, _]: &[u8; 4]| wide(*r) | wide(*g) << 10 | wide(*b) << 20 | 3 << 30;
                picture.pixels().iter().map(pack).collect()
            }
            _ => picture.pixels().iter().map(|pixel| u32::from_le_bytes(*pixel)).collect(),
        };
        gpu.queue.write_texture(
            self.texture.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.size.x * 4),
                rows_per_image: None,
            },
            self.texture.size(),
        );
    }

    /// Starts reading a canvas back.
    pub(crate) fn read(&self, gpu: &Gpu) -> Reading {
        // Rows in a buffer start at multiples of 256 bytes.
        let row = (self.size.x * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read back"),
            size: u64::from(row) * u64::from(self.size.y),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("read back") });
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            self.texture.size(),
        );
        gpu.queue.submit([encoder.finish()]);
        let (tell, told) = mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            // Nobody listens any more if the reading was given up.
            let _ = tell.send(result.map_err(|e| e.to_string()));
        });
        Reading { buffer, row, size: self.size, told }
    }
}

/// A picture on its way back from the GPU.
#[derive(Debug)]
pub struct Reading {
    buffer: wgpu::Buffer,
    row: u32,
    size: UVec2,
    told: Receiver<Result<(), String>>,
}

/// Gives the memory back at once, as a texture does.
impl Drop for Reading {
    fn drop(&mut self) {
        self.buffer.destroy();
    }
}

impl Reading {
    /// The picture, once it has arrived. Call [`Gpu::poll`] in between.
    pub fn poll(&mut self) -> Option<Result<Picture, GpuError>> {
        match self.told.try_recv() {
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                Some(Err(GpuError::ReadBack("the device is gone".to_owned())))
            }
            Ok(result) => Some(result.map_err(GpuError::ReadBack).and_then(|()| self.unpack())),
        }
    }

    fn unpack(&self) -> Result<Picture, GpuError> {
        let bytes =
            self.buffer.get_mapped_range(..).map_err(|e| GpuError::ReadBack(e.to_string()))?;
        // A canvas is opaque, and memory that nobody has written is not.
        if bytes.get(3) == Some(&0) {
            return Err(GpuError::ReadBack("nothing was drawn".to_owned()));
        }
        let mut pixels = Vec::with_capacity(self.size.x as usize * self.size.y as usize);
        for row in bytes.chunks_exact(self.row as usize) {
            pixels.extend(row.as_chunks::<4>().0.iter().take(self.size.x as usize));
        }
        Picture::from_pixels(self.size, pixels)
            .ok_or_else(|| GpuError::ReadBack("wrong size".to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        canvas::{Canvas, Target},
        testing::{gpu, read},
    };
    use lens_core::{color::Rgb, glam::uvec2};
    use lens_plan::frame::Frame;

    #[test]
    fn pictures_of_any_width_come_back_unchanged() {
        let gpu = gpu();
        for size in [uvec2(1, 1), uvec2(63, 5), uvec2(64, 3), uvec2(65, 9), uvec2(500, 2)] {
            let picture = Picture::paint(size, |p| {
                let [a, b, c, _] = (p.x * 31 + p.y * 1009).to_le_bytes();
                Rgb([a, b, c])
            });
            let canvas = Sheet::canvas(&gpu, size);
            canvas.fill(&gpu, &picture);
            assert_eq!(read(&gpu, &canvas), picture);
        }
    }

    /// A GPU that gives up on a program throws its work away and does not say so.
    #[test]
    fn a_canvas_that_was_not_drawn_is_no_picture() {
        let gpu = gpu();
        let mut reading = Sheet::canvas(&gpu, uvec2(3, 2)).read(&gpu);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert!(matches!(reading.poll(), Some(Err(GpuError::ReadBack(_)))));
    }

    /// A browser keeps what nobody uses any more until its garbage collector comes. So nobody
    /// must be able to use it.
    #[test]
    fn the_memory_of_a_picture_ends_with_it() {
        let gpu = gpu();
        let is_destroyed = || {
            let message = gpu.take_fault().map(|fault| fault.message);
            message.is_some_and(|message| message.contains("has been destroyed"))
        };
        let sheet = Sheet::canvas(&gpu, uvec2(4, 4));
        let (view, reading) = (sheet.view.clone(), sheet.read(&gpu));
        let buffer = reading.buffer.clone();
        assert_eq!(gpu.take_fault(), None);
        drop((sheet, reading));
        let target = Target { view: &view, format: Sheet::CANVAS, size: uvec2(4, 4) };
        Canvas::new(&gpu).draw(&gpu, target, &Frame::default(), &[]);
        assert!(is_destroyed());
        gpu.queue.write_buffer(&buffer, 0, &[0; 4]);
        assert!(is_destroyed());
    }

    #[test]
    fn a_mistake_is_reported_and_does_not_panic() {
        let gpu = gpu();
        assert_eq!(gpu.take_fault(), None);
        let edge = gpu.caps().texture_edge;
        let _too_large = Sheet::new(&gpu, uvec2(edge + 1, 1));
        assert!(gpu.take_fault().is_some_and(|fault| !fault.is_out_of_memory));
        assert_eq!((gpu.take_fault(), gpu.lost()), (None, None));
    }
}
