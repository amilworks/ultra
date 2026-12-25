//! Where a ray is evaluated: "Segment" and "Planes" of a volume in `docs/picture.md`.

use lens_core::{
    Axis,
    glam::{DMat3, DVec3, IVec3},
    num,
};

use crate::{interval::Interval, volume::VisibleBox};

/// A ray `q(t) = origin + t · direction` in coordinates of the level.
pub(crate) struct Ray {
    origin: DVec3,
    pub(crate) direction: DVec3,
    /// The origin as it is compared with edges, see [`Ray::crossing`].
    compared: DVec3,
    /// The main axis `a`, along which the ray crosses the most samples.
    main: usize,
    /// Step 2: where the visible part starts and ends.
    pub(crate) enter: f64,
    pub(crate) leave: f64,
    /// The axis across the side of the box through which the ray enters. `None` if it starts
    /// at the eye.
    pub(crate) side: Option<Axis>,
    /// `|A d| / |d_a|`: world units per sample along the main axis.
    stretch: f64,
    /// The direction in the world, of length 1.
    pub(crate) view: DVec3,
}

impl Ray {
    /// `None` if no part of the ray is visible. Only where `direction` points matters.
    pub(crate) fn new(
        origin: DVec3,
        direction: DVec3,
        to_world: DMat3,
        visible: &VisibleBox,
        has_eye: bool,
    ) -> Option<Self> {
        // In a perspective view its length is that of the camera's scale. The square of a very
        // small one is 0, and a quotient by it is infinite.
        let direction = direction / direction.abs().max_element();
        let main = main_axis(direction);
        // A ray can run along an edge across the other two axes, for its whole length. There
        // "Edges" applies. Along the main axis it only passes edges, and `ε` would make every
        // cell that touches the segment overlap it by exactly `ε`.
        let mut compared = origin + num::EDGE;
        compared[main] = origin[main];
        let world = to_world * direction;
        let speed = world.length();
        let mut ray = Self {
            origin,
            direction,
            compared,
            main,
            enter: if has_eye { 0.0 } else { f64::NEG_INFINITY },
            leave: f64::INFINITY,
            side: None,
            stretch: speed / direction[main].abs(),
            view: world / speed,
        };
        for axis in Axis::ALL {
            let i = axis.index();
            let side = visible.sides[i];
            if direction[i] == 0.0 {
                if !(side.low..side.high).contains(&compared[i]) {
                    return None;
                }
                continue;
            }
            let (near, far) =
                if direction[i] > 0.0 { (side.low, side.high) } else { (side.high, side.low) };
            let (enter, leave) = (ray.crossing(i, near), ray.crossing(i, far));
            if enter > ray.enter {
                ray.enter = enter;
                ray.side = Some(axis);
            }
            ray.leave = ray.leave.min(leave);
        }
        // Cameras come from outside. One that is nowhere, or points nowhere, sees nothing.
        let length = ray.leave - ray.enter;
        (length > 0.0 && length.is_finite()).then_some(ray)
    }

    pub(crate) fn at(&self, t: f64) -> DVec3 {
        self.origin + self.direction * t
    }

    /// The sample whose box the ray is in. Its walls are edges.
    pub(crate) fn box_at(&self, t: f64) -> IVec3 {
        num::floor_ivec3(self.compared + self.direction * t + 0.5)
    }

    /// Where the ray crosses an edge across an axis.
    pub(crate) fn crossing(&self, axis: usize, edge: f64) -> f64 {
        (edge - self.compared[axis]) / self.direction[axis]
    }

    /// How far a piece of the ray goes along the main axis, in samples.
    pub(crate) fn samples_between(&self, enter: f64, leave: f64) -> f64 {
        (leave - enter) * self.direction[self.main].abs()
    }

    /// Step 3: the planes that count, from front to back. `h` is the distance between them.
    pub(crate) fn planes(&self, h: f64) -> impl Iterator<Item = Plane> {
        let along = |t: f64| self.at(t)[self.main];
        let (start, end) = (along(self.enter), along(self.leave));
        let segment = Interval { low: start.min(end), high: start.max(end) };
        let first = num::floor_i32(segment.low / h + 0.5);
        let last = num::floor_i32(segment.high / h + 0.5);
        let rising = self.direction[self.main] > 0.0;
        (first..=last)
            .map(move |k| if rising { k } else { last - (k - first) })
            .filter_map(move |k| self.plane(f64::from(k) * h, h, segment))
    }

    /// The plane at `position` along the main axis, if it counts.
    fn plane(&self, position: f64, h: f64, segment: Interval) -> Option<Plane> {
        let overlap = Interval::around(position, h).overlap(segment);
        if overlap <= num::EDGE {
            return None;
        }
        let mut q = self.at((position - self.origin[self.main]) / self.direction[self.main]);
        q[self.main] = position;
        Some(Plane { q, length: overlap * self.stretch, on_layer: position.fract() == 0.0 })
    }
}

/// A place where a ray is evaluated.
pub(crate) struct Plane {
    /// Where it is, in coordinates of the level.
    pub(crate) q: DVec3,
    /// `ℓ`: the length of the ray that it stands for, in world units.
    pub(crate) length: f64,
    /// Whether it is a layer of samples, and not the middle between two of them.
    pub(crate) on_layer: bool,
}

/// The first axis in order, unless a later one is crossed clearly faster.
fn main_axis(direction: DVec3) -> usize {
    let speed = direction.abs();
    let mut main = 0;
    for axis in [1, 2] {
        if speed[axis] > 1.001 * speed[main] {
            main = axis;
        }
    }
    main
}
