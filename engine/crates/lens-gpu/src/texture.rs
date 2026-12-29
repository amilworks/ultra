//! Textures that give their memory back.

use std::ops::Deref;

use crate::Gpu;

/// A texture whose memory ends with it. A browser would keep the memory until its garbage
/// collector finds the texture. That may take long, and the next file needs room before.
#[derive(Debug)]
pub(crate) struct Texture(wgpu::Texture);

impl Texture {
    pub(crate) fn new(gpu: &Gpu, description: &wgpu::TextureDescriptor<'_>) -> Self {
        Self(gpu.device.create_texture(description))
    }
}

impl Deref for Texture {
    type Target = wgpu::Texture;

    fn deref(&self) -> &wgpu::Texture {
        &self.0
    }
}

impl Drop for Texture {
    fn drop(&mut self) {
        self.0.destroy();
    }
}
