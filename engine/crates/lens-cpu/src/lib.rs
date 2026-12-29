//! The reference renderer: `docs/picture.md` written down in `f64`, without shortcuts.
//!
//! It is the judge of the fast renderer. Both were written from the same text, separately, and
//! share no code beyond `lens-core`. This one draws one viewport from one level whose samples
//! are all in memory. So what the text says about the choice of the level, the automatic window
//! and data that is not there has no code here.
//!
//! Every module is one part of the text. Step numbers in comments are those of the text.
//!
//! | Module | Part of `docs/picture.md` |
//! |---|---|
//! | `interval` | Shared rules: positions, edges |
//! | `grid` | Shared rules: missing samples |
//! | `channels` | Shared rules: tone, colour, mixing, extremes |
//! | `labels` | Shared rules: labels |
//! | `slice` | A slice |
//! | `volume` | A volume: box, value, several rays |
//! | `planes` | A volume: segment, planes |
//! | `modes` | A volume: mode |
//! | `faces` | A volume: cut faces |
//! | `light` | A volume: light |
//! | `label_walk` | Labels in a volume |
//!
//! The rules for settings and for colour pictures are in [`View::for_source`].

#![warn(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

mod channels;
mod faces;
mod grid;
mod interval;
mod label_walk;
mod labels;
mod light;
mod modes;
mod planes;
mod slice;
mod volume;

use lens_core::{
    SourceInfo,
    camera::Extent,
    color::Rgb,
    glam::{DVec3, UVec2, UVec3},
    num,
    picture::Picture,
    tone::quantise,
    view::{Camera, View},
};

use crate::{grid::Grid, slice::Slice, volume::Volume};

/// Where the samples come from.
pub trait Samples {
    /// The code of a sample, or `None` if it has no value. `index` is inside the level.
    fn code(&self, level: u32, time: u32, channel: u32, index: UVec3) -> Option<f64>;
}

/// One viewport.
#[derive(Clone, Copy, Debug)]
pub struct Shot<'a, S> {
    /// What the samples mean.
    pub info: &'a SourceInfo,
    /// The samples.
    pub samples: &'a S,
    /// How they are shown.
    pub view: &'a View,
    /// From where.
    pub camera: &'a Camera,
    /// The size of the viewport. Its corner is the corner of a device pixel.
    pub extent: Extent,
    /// The level to read, as whoever compares has chosen it.
    pub level: u32,
    /// The colour where there is no data.
    pub background: Rgb,
    /// The colour in a slice for samples without a value.
    pub pending: Rgb,
}

impl<S: Samples> Shot<'_, S> {
    /// Draws the picture. It is empty if the source has no such level.
    #[must_use]
    pub fn render(&self) -> Picture {
        let device = self.extent.device().round();
        let size = UVec2::new(num::ceil_u32(device.x), num::ceil_u32(device.y));
        let (view, _) = self.view.for_source(self.info);
        // Cameras come from outside. One without a place or a direction meets no sample.
        let is_usable = match self.camera {
            Camera::Plane(camera) => camera.scale > 0.0,
            Camera::Volume(camera) => camera.scale > 0.0,
        };
        let grid = Grid::new(self.info, self.samples, self.level, view.time);
        let Some(grid) = grid.filter(|_| is_usable) else {
            return Picture::new(size, self.background);
        };
        let background = DVec3::from(self.background.unit());
        let output =
            |color: Option<DVec3>| Rgb(color.unwrap_or(background).to_array().map(quantise));
        match self.camera {
            Camera::Plane(camera) => {
                let slice = Slice::new(self.info, &view, camera, self.extent, grid);
                let pending = DVec3::from(self.pending.unit());
                Picture::paint(size, |pixel| output(slice.color(pixel, pending)))
            }
            Camera::Volume(camera) => {
                let volume = Volume::new(self.info, &view, camera, self.extent, grid, background);
                Picture::paint(size, |pixel| output(volume.color(pixel)))
            }
        }
    }
}
