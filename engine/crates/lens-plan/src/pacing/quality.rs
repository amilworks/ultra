//! How well a pass is drawn, and how much work that is.

use lens_core::{
    glam::{DVec2, UVec2, Vec2},
    num,
};

use crate::frame::{Filter, Pass, PassKind, PlanePass, Rect};

/// How well a pass is drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quality {
    /// Pixels drawn per device pixel, along each axis.
    pub resolution: f64,
    /// Distance between positions in a volume, or between slices of a slab, compared with the
    /// exact picture.
    pub stride: f32,
    /// Whether the GPU's own filter may be used, and one ray per pixel is enough.
    pub is_preview: bool,
}

/// From exact to rough. The steps between previews are small, at most two fifths more work,
/// because quality rises by trying the next better one.
pub(super) const LADDER: [Quality; 16] = [
    Quality::EXACT,
    Quality::preview(1.0, 2.0),
    Quality::preview(0.87, 2.0),
    Quality::preview(0.75, 2.0),
    Quality::preview(0.65, 2.0),
    Quality::preview(0.57, 2.0),
    Quality::preview(0.5, 2.0),
    Quality::preview(0.43, 2.0),
    Quality::preview(0.38, 2.0),
    Quality::preview(0.4, 3.0),
    Quality::preview(0.35, 3.0),
    Quality::preview(0.3, 3.0),
    Quality::preview(0.26, 3.0),
    Quality::preview(0.26, 4.0),
    Quality::preview(0.22, 4.0),
    Quality::preview(0.19, 4.0),
];

/// Slices of a slab that a preview reads, at most.
const PREVIEW_SLICES: u32 = 64;

impl Quality {
    /// The picture that `docs/picture.md` defines.
    pub const EXACT: Self = Self { resolution: 1.0, stride: 1.0, is_preview: false };

    const fn preview(resolution: f64, stride: f32) -> Self {
        Self { resolution, stride, is_preview: true }
    }

    /// Millions of samples that the GPU reads for a pass, and pixels that it writes.
    pub(super) fn work(self, pass: &Pass) -> f64 {
        let size = pass.rect.size;
        let filter = self.filter(pass);
        // The pixels that show data, and the samples for each of them.
        let (seen, samples) = match &pass.kind {
            // Of a slab of labels, one slice is shown.
            PassKind::Plane(plane) if pass.labels => (plane.base.covered(size), 1.0),
            PassKind::Plane(plane) => {
                let under_pixel = plane.levels.first().map_or(DVec2::ONE, |level| {
                    (level.grid.step / self.resolution).map(|pixel| filter.width(pixel) + 1.0)
                });
                let slices = f64::from(slices(plane).div_ceil(self.every(plane)));
                (plane.base.covered(size), under_pixel.element_product() * slices)
            }
            PassKind::Volume(volume) => {
                let (_, direction) = volume.rays.at(size.as_dvec2() / 2.0);
                let depth = (volume.high - volume.low)[direction.abs().max_position()];
                let positions = depth / f64::from(volume.plane_distance * self.stride);
                let rays = if self.is_preview { 1.0 } else { f64::from(volume.rays_per_pixel) };
                let samples = match filter {
                    Filter::Nearest => 1.0,
                    // The GPU's own filter reads eight too, but it is made for that.
                    Filter::Fast => 2.0,
                    Filter::Linear => 8.0,
                };
                (volume.covered(size), samples * positions * rays.powi(2))
            }
        };
        let area = |size: UVec2| size.as_dvec2().element_product();
        let channels = num::count(pass.channels.len() as u64);
        (area(size) + area(seen.size) * samples * channels) * self.resolution.powi(2) / 1e6
    }

    /// How samples are blended. A pixel of a preview shows only those nearest to its centre.
    fn filter(self, pass: &Pass) -> Filter {
        let is_reduced = match &pass.kind {
            PassKind::Plane(plane) if !pass.labels => plane.levels.iter().any(|level| {
                level.grid.step.abs().max_element() / self.resolution > 1.0 + num::EDGE
            }),
            _ => false,
        };
        match pass.filter {
            Filter::Linear if self.is_preview => Filter::Fast,
            Filter::Nearest if self.is_preview && is_reduced => Filter::Fast,
            filter => filter,
        }
    }

    /// Every how-manieth slice of a slab is read.
    fn every(self, plane: &PlanePass) -> u32 {
        if !self.is_preview {
            return 1;
        }
        num::ceil_u32(self.stride.into()).max(slices(plane).div_ceil(PREVIEW_SLICES))
    }

    /// The pass to draw for this quality. Its rectangle starts at zero and has the
    /// size of the picture to draw, which is then enlarged to the pass's own size.
    #[must_use]
    pub fn apply(self, pass: &Pass) -> Pass {
        let size = pass.rect.size;
        let scaled =
            |n: u32| num::ceil_u32((f64::from(n) * self.resolution).round()).clamp(1, n.max(1));
        let reduced = UVec2::new(scaled(size.x), scaled(size.y));
        let grow = size.as_dvec2() / reduced.as_dvec2();
        let mut out = pass.clone();
        out.rect = Rect { min: UVec2::ZERO, size: reduced };
        out.filter = self.filter(pass);
        match &mut out.kind {
            PassKind::Plane(plane) => {
                plane.every = self.every(plane);
                plane.base.step *= grow;
                for level in &mut plane.levels {
                    level.grid.step *= grow;
                    // Always the same slices, wherever the slab begins. Others would flicker
                    // while it moves.
                    let first = level.first.next_multiple_of(plane.every);
                    let end = level.first + level.count;
                    if plane.every > 1 && first < end {
                        (level.first, level.count, level.ends) = (first, end - first, Vec2::ONE);
                    }
                }
            }
            PassKind::Volume(volume) => {
                volume.rays.origin_du *= grow.x;
                volume.rays.origin_dv *= grow.y;
                volume.rays.direction_du *= grow.x;
                volume.rays.direction_dv *= grow.y;
                volume.plane_distance *= self.stride;
                if self.is_preview {
                    volume.rays_per_pixel = 1;
                }
            }
        }
        out
    }
}

/// Slices of the finest level that are shown as one.
fn slices(plane: &PlanePass) -> u32 {
    plane.levels.first().map_or(1, |level| level.count)
}
