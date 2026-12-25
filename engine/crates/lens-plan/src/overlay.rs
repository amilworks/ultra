//! Lines over the picture that show where the slices are.

use lens_core::{
    Axis, Layout, SourceInfo,
    camera::{Extent, PlaneFrame, VolumeCamera},
    color::Rgb,
    glam::{DVec2, DVec3, Vec2},
    num::narrow,
};

use crate::frame::{Line, Rect};

/// Half the gap in the middle of a crosshair, in logical pixels, so that it does not cover the
/// sample it points at.
const GAP: f64 = 14.0;
/// Width in logical pixels and opacity of a line, and of the dark edge under it. The edge keeps
/// it visible over bright data.
const LINE: (f64, f32) = (1.0, 0.9);
const EDGE: (f64, f32) = (3.0, 0.45);

/// Collects the lines over one viewport.
#[derive(Debug, Default)]
pub(crate) struct Pen {
    /// Both ends, in device pixels of the viewport.
    lines: Vec<[DVec2; 2]>,
}

impl Pen {
    /// The lines where other slices through `focus` cut this one. `is_shown` tells which of
    /// them are on the stage.
    pub(crate) fn crosshair(
        &mut self,
        (frame, extent): (&PlaneFrame, Extent),
        layout: Layout,
        focus: DVec3,
        is_shown: impl Fn(Axis) -> bool,
    ) {
        let at = frame.project(focus);
        let size = extent.device();
        let gap = GAP * extent.pixel_ratio;
        if is_shown(layout.right.axis) {
            self.lines.push([DVec2::new(at.x, 0.0), DVec2::new(at.x, at.y - gap)]);
            self.lines.push([DVec2::new(at.x, at.y + gap), DVec2::new(at.x, size.y)]);
        }
        if is_shown(layout.down.axis) {
            self.lines.push([DVec2::new(0.0, at.y), DVec2::new(at.x - gap, at.y)]);
            self.lines.push([DVec2::new(at.x + gap, at.y), DVec2::new(size.x, at.y)]);
        }
    }

    /// The outline of the slice across `normal` in the volume.
    pub(crate) fn slice(
        &mut self,
        info: &SourceInfo,
        (camera, extent): (&VolumeCamera, Extent),
        normal: Axis,
        slice: f64,
    ) {
        let size = info.size().as_dvec3();
        let [a, b] = normal.others().map(Axis::index);
        let corner = |from_a: f64, from_b: f64| {
            let mut corner = DVec3::splat(slice);
            corner[a] = from_a * size[a] - 0.5;
            corner[b] = from_b * size[b] - 0.5;
            // A corner behind the eye has no place in the picture.
            camera.project(extent, info.space.index_to_world.transform_point3(corner))
        };
        let corners = [corner(0.0, 0.0), corner(1.0, 0.0), corner(1.0, 1.0), corner(0.0, 1.0)];
        for (from, to) in corners.into_iter().zip(corners.into_iter().cycle().skip(1)) {
            if let (Some((from, _)), Some((to, _))) = (from, to) {
                self.lines.push([from, to]);
            }
        }
    }

    /// Hands the lines over, all edges first, so that none of them covers another line.
    pub(crate) fn finish(self, rect: Rect, pixel_ratio: f64, color: Rgb, lines: &mut Vec<Line>) {
        let corner = rect.min.as_dvec2();
        let place = |p: DVec2| Vec2::new(narrow(p.x + corner.x), narrow(p.y + corner.y));
        for ((width, opacity), color) in [(EDGE, Rgb::BLACK), (LINE, color)] {
            lines.extend(self.lines.iter().map(|&[from, to]| Line {
                from: place(from),
                to: place(to),
                width: narrow((width * pixel_ratio).max(1.0)),
                color,
                opacity,
                clip: rect,
            }));
        }
    }
}
