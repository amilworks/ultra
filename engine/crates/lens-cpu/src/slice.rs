//! "A slice" in `docs/picture.md`.

use lens_core::{
    Axis, Semantics, SourceInfo,
    average::Average,
    camera::{Extent, PlaneCamera, PlaneFrame},
    color::label_of,
    glam::{DVec3, IVec3, UVec2, UVec3},
    num,
    view::{Interpolation, Projection, View},
};

use crate::{
    Samples,
    channels::{Channel, Channels, Mean},
    grid::Grid,
    interval::Interval,
    labels,
};

pub(crate) struct Slice<'a, S> {
    grid: Grid<'a, S>,
    channels: Channels,
    labels: bool,
    interpolation: Interpolation,
    projection: Projection,
    frame: PlaneFrame,
    /// Width and height of a pixel in samples of the level, along each axis.
    pixel: DVec3,
    /// The axes that run to the right and down.
    in_plane: [Axis; 2],
    /// The size of level 0.
    size: UVec3,
    /// Step 2: the slices of the level that are shown, and how much of each.
    slices: Vec<(i32, f64)>,
}

impl<'a, S: Samples> Slice<'a, S> {
    pub(crate) fn new(
        info: &SourceInfo,
        view: &View,
        camera: &PlaneCamera,
        extent: Extent,
        grid: Grid<'a, S>,
    ) -> Self {
        let normal = camera.normal;
        let base = info.size()[normal.index()];
        let nearest = num::nearest_sample(view.focus[normal.index()]);
        let focus = f64::from(nearest.min(num::to_i32(base) - 1).max(0));
        let layout = info.space.layout(normal, view.convention);
        let frame = camera.frame(&info.space, extent, focus, layout);
        let labels = info.semantics == Semantics::Labels;
        let channels = Channels::new(info, view);
        Self {
            channels: if labels { channels } else { channels.that_compare() },
            labels,
            interpolation: view.interpolation,
            projection: view.slab.projection,
            frame,
            pixel: (frame.du + frame.dv).abs() / grid.geometry.scale,
            in_plane: layout.axes().map(|run| run.axis),
            size: info.size(),
            slices: slices(&grid, normal, base, focus, view.slab.slices[normal.index()]),
            grid,
        }
    }

    /// `None` outside. `pending` is the colour of a place without a value.
    pub(crate) fn color(&self, pixel: UVec2, pending: DVec3) -> Option<DVec3> {
        let p = self.frame.at(pixel.as_dvec2() + 0.5);
        // Step 1.
        let is_inside =
            |axis: Axis| Interval::of_row(self.size[axis.index()]).holds(p[axis.index()]);
        if !self.in_plane.into_iter().all(is_inside) {
            return None;
        }
        // Steps 3 and 4.
        let q = self.grid.geometry.from_base(p);
        let [columns, rows] = self.in_plane.map(|axis| self.under_pixel(axis, q[axis.index()]));
        let codes = self.channels.codes(|channel| {
            let values = self
                .slices
                .iter()
                .map(|&(slice, overlap)| (self.average(channel, slice, &columns, &rows), overlap));
            self.project(channel, values)
        });
        // Step 5.
        let color = if self.labels {
            codes.first().copied().flatten().map(|code| labels::color(label_of(code)))
        } else {
            self.channels.mark(&codes).or_else(|| self.channels.color(&codes))
        };
        Some(color.unwrap_or(pending))
    }

    /// Step 3 for one axis: which samples a pixel shows, and how much of each.
    fn under_pixel(&self, axis: Axis, q: f64) -> UnderPixel {
        let row = Interval::of_row(self.grid.geometry.size[axis.index()]);
        let last = self.grid.last(axis);
        let q = q.max(row.low).min(row.high);
        let width = self.pixel[axis.index()];
        // `ε`: at 100 % rounding must not decide between one sample and an average of two.
        let is_enlarged = width <= 1.0 + num::EDGE;
        if self.labels || (self.interpolation == Interpolation::Nearest && is_enlarged) {
            let sample = num::nearest_sample(q).min(last).max(0);
            return UnderPixel { area: Interval::of_sample(sample), first: sample, last: sample };
        }
        let area = Interval::around(q, width.max(1.0));
        UnderPixel {
            area,
            first: num::floor_i32(area.low + 0.5).max(0),
            last: num::floor_i32(area.high + 0.5).min(last),
        }
    }

    /// Step 3 for one slice.
    fn average(
        &self,
        channel: &Channel,
        slice: i32,
        columns: &UnderPixel,
        rows: &UnderPixel,
    ) -> Option<f64> {
        let [right, down] = self.in_plane.map(Axis::index);
        let mut index = IVec3::splat(slice);
        let mut average = Average::default();
        for (row, height) in rows.weights() {
            index[down] = row;
            for (column, width) in columns.weights() {
                index[right] = column;
                let code = self.grid.code(channel.number, index);
                average.add(width * height, code.map(|code| channel.counted(code)));
            }
        }
        average.finish()
    }

    /// Step 4.
    fn project(
        &self,
        channel: &Channel,
        values: impl Iterator<Item = (Option<f64>, f64)>,
    ) -> Option<f64> {
        let known = values.filter_map(|(code, overlap)| Some((code?, overlap)));
        match self.projection {
            Projection::Maximum => known.map(|(c, _)| c).reduce(|a, b| channel.larger(a, b)),
            Projection::Minimum => known.map(|(c, _)| c).reduce(|a, b| channel.smaller(a, b)),
            Projection::Mean => {
                let mut mean = Mean::default();
                known.for_each(|(code, overlap)| mean.add(overlap, code));
                mean.finish()
            }
        }
    }
}

/// Step 2: the slices of the level that show `count` slices of level 0 around the focus, and
/// their overlap with them. `base` is the number of slices in level 0.
fn slices<S: Samples>(
    grid: &Grid<'_, S>,
    normal: Axis,
    base: u32,
    focus: f64,
    count: u32,
) -> Vec<(i32, f64)> {
    if count <= 1 {
        let sample = grid.geometry.sample_at(normal, focus);
        return sample.map(|sample| (num::to_i32(sample), 1.0)).into_iter().collect();
    }
    let first = focus - f64::from((count - 1) / 2);
    let slab = Interval { low: first - 0.5, high: first + f64::from(count) - 0.5 };
    grid.overlapping(normal, slab.cut_to(Interval::of_row(base)))
}

/// The samples of the level under a pixel, along one axis.
struct UnderPixel {
    /// The area that is averaged.
    area: Interval,
    /// The samples in it that exist.
    first: i32,
    last: i32,
}

impl UnderPixel {
    /// Each sample and the length of its interval in the area.
    fn weights(&self) -> impl Iterator<Item = (i32, f64)> {
        let area = self.area;
        (self.first..=self.last).map(move |i| (i, Interval::of_sample(i).overlap(area)))
    }
}
