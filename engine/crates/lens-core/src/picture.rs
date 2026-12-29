//! A finished picture.

use glam::UVec2;

use crate::color::Rgb;

/// Pixels of 8-bit sRGB colour with opacity, row by row from the top left.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    size: UVec2,
    pixels: Vec<[u8; 4]>,
}

impl Picture {
    /// An opaque picture of one colour.
    #[must_use]
    pub fn new(size: UVec2, Rgb([r, g, b]): Rgb) -> Self {
        Self { size, pixels: vec![[r, g, b, 255]; size.x as usize * size.y as usize] }
    }

    /// A picture from its pixels. `None` if their number does not match the size.
    #[must_use]
    pub fn from_pixels(size: UVec2, pixels: Vec<[u8; 4]>) -> Option<Self> {
        (pixels.len() == size.x as usize * size.y as usize).then_some(Self { size, pixels })
    }

    /// Computes every pixel on its own.
    #[must_use]
    pub fn paint(size: UVec2, mut pixel: impl FnMut(UVec2) -> Rgb) -> Self {
        let pixels = (0..size.y)
            .flat_map(|y| (0..size.x).map(move |x| UVec2::new(x, y)))
            .map(|at| {
                let Rgb([r, g, b]) = pixel(at);
                [r, g, b, 255]
            })
            .collect();
        Self { size, pixels }
    }

    /// Width and height.
    #[must_use]
    pub const fn size(&self) -> UVec2 {
        self.size
    }

    /// All pixels, row by row.
    #[must_use]
    pub fn pixels(&self) -> &[[u8; 4]] {
        &self.pixels
    }

    /// One pixel, or `None` outside the picture.
    #[must_use]
    pub fn get(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.size.x || y >= self.size.y {
            return None;
        }
        self.pixels.get(y as usize * self.size.x as usize + x as usize).copied()
    }
}
