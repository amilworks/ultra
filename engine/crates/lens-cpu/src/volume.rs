//! "A volume" in `docs/picture.md`: the box, the value at a position, and the rays of a pixel.
//! The modules for the other steps add to [`Volume`].

use lens_core::{
    Axis, Semantics, SourceInfo,
    average::Average,
    camera::{Extent, RayFrame, VolumeCamera},
    glam::{DMat3, DVec2, DVec3, IVec3, UVec2, UVec3},
    num,
    view::{Interpolation, View, VolumeMode, VolumeStyle},
};

use crate::{
    Samples,
    channels::{Channels, Codes},
    grid::Grid,
    interval::Interval,
    planes::Ray,
};

pub(crate) struct Volume<'a, S> {
    pub(crate) grid: Grid<'a, S>,
    pub(crate) channels: Channels,
    pub(crate) style: VolumeStyle,
    interpolation: Interpolation,
    labels: bool,
    pub(crate) visible: VisibleBox,
    frame: RayFrame,
    has_eye: bool,
    /// Rays along each side of a pixel.
    rays: u32,
    /// `A`: index differences of the level to world coordinates.
    to_world: DMat3,
    /// The inverse transpose of `A`: gradients of the level to world coordinates.
    pub(crate) gradient_to_world: DMat3,
    /// `Δs₀`: the finest sample distance of level 0.
    pub(crate) finest: f64,
    pub(crate) background: DVec3,
}

impl<'a, S: Samples> Volume<'a, S> {
    pub(crate) fn new(
        info: &SourceInfo,
        view: &View,
        camera: &VolumeCamera,
        extent: Extent,
        grid: Grid<'a, S>,
        background: DVec3,
    ) -> Self {
        let to_world =
            info.space.index_to_world.matrix3 * DMat3::from_diagonal(grid.geometry.scale);
        Self {
            channels: Channels::new(info, view),
            style: view.volume,
            interpolation: view.volume.interpolation,
            labels: info.semantics == Semantics::Labels,
            visible: VisibleBox::new(view.volume.clip, info.size(), &grid),
            frame: camera.rays(&info.space, extent),
            has_eye: camera.perspective().is_some(),
            rays: rays_per_side(camera.scale / extent.pixel_ratio, to_world),
            to_world,
            gradient_to_world: to_world.inverse().transpose(),
            finest: info.space.finest_spacing(),
            background,
            grid,
        }
    }

    /// `None` where there is nothing to see.
    pub(crate) fn color(&self, pixel: UVec2) -> Option<DVec3> {
        if self.labels {
            return self.first_label(&self.ray(pixel.as_dvec2() + 0.5)?);
        }
        // Step 8. A projection is made of the codes on all rays, so that a bright speck keeps its
        // brightness however many samples a pixel covers. Matter has a colour on every ray.
        let rays = self.rays(pixel);
        match self.style.mode {
            VolumeMode::Maximum => self.maximum(rays.flatten()),
            VolumeMode::Mean => self.mean(rays.flatten()),
            VolumeMode::Composite => Some(self.average(rays, |ray| self.composite(ray))),
            VolumeMode::Surface => Some(self.average(rays, |ray| self.surface(ray))),
        }
    }

    /// Step 8: the rays of a pixel, `None` for those that miss the box.
    fn rays(&self, pixel: UVec2) -> impl Iterator<Item = Option<Ray>> {
        let n = self.rays;
        (0..n * n).map(move |i| {
            let place = DVec2::new(f64::from(i % n), f64::from(i / n)) + 0.5;
            self.ray(pixel.as_dvec2() + place / f64::from(n))
        })
    }

    /// Step 8: the average of the rays' results.
    fn average(
        &self,
        rays: impl Iterator<Item = Option<Ray>>,
        result: impl Fn(&Ray) -> Option<DVec3>,
    ) -> DVec3 {
        let results = rays.map(|ray| ray.and_then(|ray| result(&ray)).unwrap_or(self.background));
        results.sum::<DVec3>() / f64::from(self.rays * self.rays)
    }

    /// The ray behind a pixel coordinate. `None` if it misses the box.
    fn ray(&self, pixel: DVec2) -> Option<Ray> {
        let (origin, direction) = self.frame.at(pixel);
        let origin = self.grid.geometry.from_base(origin);
        let direction = direction / self.grid.geometry.scale;
        Ray::new(origin, direction, self.to_world, &self.visible, self.has_eye)
    }

    /// Step 4 for one channel.
    pub(crate) fn value(&self, channel: u32, q: DVec3) -> Option<f64> {
        let code = |index: IVec3| self.grid.code(channel, self.visible.nearest(index));
        match self.interpolation {
            Interpolation::Linear => trilinear(q, code),
            Interpolation::Nearest => code(num::nearest_samples(q)),
        }
    }

    /// Step 4 for all channels.
    pub(crate) fn values(&self, q: DVec3) -> Codes {
        self.channels.codes(|channel| self.value(channel.number, q))
    }
}

/// Step 8: how many rays there are along each side of a pixel. `pixel` is its width in the
/// world.
fn rays_per_side(pixel: f64, to_world: DMat3) -> u32 {
    let [x, y, z] = to_world.to_cols_array_2d().map(|column| DVec3::from(column).length());
    num::ceil_u32(pixel / x.min(y).min(z) - num::EDGE).clamp(1, 8)
}

/// The average of the 8 samples around a position.
pub(crate) fn trilinear(q: DVec3, code: impl Fn(IVec3) -> Option<f64>) -> Option<f64> {
    let low = q.floor();
    let far = q - low;
    let (low, near) = (num::floor_ivec3(low), DVec3::ONE - far);
    let mut average = Average::default();
    for (z, across_z) in [(0, near.z), (1, far.z)] {
        for (y, across_y) in [(0, near.y), (1, far.y)] {
            for (x, across_x) in [(0, near.x), (1, far.x)] {
                let weight = across_x * across_y * across_z;
                // On a layer half of them weigh nothing. They need not be read.
                if weight > 0.0 {
                    average.add(weight, code(low + IVec3::new(x, y, z)));
                }
            }
        }
    }
    average.finish()
}

/// Step 1: the part of the data that is not cut away.
#[derive(Default)]
pub(crate) struct VisibleBox {
    /// Its extent along each axis, in coordinates of the level.
    pub(crate) sides: [Interval; 3],
    /// Its first and last sample of the level.
    pub(crate) first: IVec3,
    pub(crate) last: IVec3,
    /// Step 6: the layer of samples that a cut exposes at the lower and at the upper side of
    /// each axis. `None` where the data ends by itself.
    pub(crate) exposed: [[Option<i32>; 2]; 3],
}

impl VisibleBox {
    fn new<S: Samples>(clip: [[f64; 2]; 3], size: UVec3, grid: &Grid<'_, S>) -> Self {
        let mut out = Self::default();
        for axis in Axis::ALL {
            let i = axis.index();
            let count = f64::from(size[i]);
            let [from, to] = clip[i].map(|part| (part * count).round());
            // The first and the last slice of level 0 that stay. There is at least one.
            let first = from.min(count - 1.0);
            let last = (to - 1.0).max(first);
            let base = Interval { low: first - 0.5, high: last + 0.5 };
            out.sides[i] = base.map(|edge| grid.local(axis, edge));

            let samples = grid.overlapping(axis, base);
            let nearest = grid.nearest(axis, f64::midpoint(first, last));
            let first_sample = samples.first().map_or(nearest, |&(sample, _)| sample);
            let last_sample = samples.last().map_or(nearest, |&(sample, _)| sample);
            out.first[i] = first_sample;
            out.last[i] = last_sample;

            let showing = |slice| grid.nearest(axis, slice).max(first_sample).min(last_sample);
            out.exposed[i] = [
                (first > 0.0).then(|| showing(first)),
                (last < count - 1.0).then(|| showing(last)),
            ];
        }
        out
    }

    /// The sample in the box that is nearest to an index.
    pub(crate) fn nearest(&self, index: IVec3) -> IVec3 {
        index.max(self.first).min(self.last)
    }
}
