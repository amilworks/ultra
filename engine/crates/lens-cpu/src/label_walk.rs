//! "Labels in a volume" in `docs/picture.md`.

use lens_core::{
    color::label_of,
    glam::{DVec3, IVec3},
    num,
};

use crate::{
    Samples, labels,
    planes::Ray,
    volume::{Volume, trilinear},
};

impl<S: Samples> Volume<'_, S> {
    /// The colour of the first label that the ray meets, walking from box to box.
    pub(crate) fn first_label(&self, ray: &Ray) -> Option<DVec3> {
        let channel = self.channels.iter().next()?.number;
        // Beyond the samples in the visible part, the nearest one goes on.
        let label_at = |index: IVec3| {
            let code = self.grid.code(channel, self.visible.nearest(index));
            code.map_or(labels::EMPTY, label_of)
        };
        let mut index = ray.box_at(ray.enter);
        let mut enter = ray.enter;
        let mut starts_here = true;
        loop {
            let (leave, axis) = way_out(ray, index);
            // A box that is only touched does not count. At 45 degrees the ray, moved as it is,
            // stays in some for exactly `EDGE`.
            if ray.samples_between(enter, leave.min(ray.leave)) > num::EDGE / 2.0 {
                let label = label_at(index);
                if label != labels::EMPTY {
                    let light = if starts_here {
                        1.0
                    } else {
                        self.light_of_shape(ray, ray.at(enter), |index| label_at(index) == label)
                    };
                    return Some(labels::color(label) * light);
                }
                starts_here = false;
            }
            if leave >= ray.leave {
                return None;
            }
            enter = enter.max(leave);
            index[axis] += if ray.direction[axis] > 0.0 { 1 } else { -1 };
        }
    }

    /// The light on a set of samples: that of the trilinear indicator "is in it".
    fn light_of_shape(&self, ray: &Ray, q: DVec3, is_in: impl Fn(IVec3) -> bool) -> f64 {
        let indicator = |index| Some(if is_in(index) { 1.0 } else { 0.0 });
        self.light_on(ray, q, 1.0, |q| trilinear(q, indicator).unwrap_or(0.0))
    }
}

/// Where the ray leaves the box of a sample, and across which axis.
fn way_out(ray: &Ray, index: IVec3) -> (f64, usize) {
    let mut out = (f64::INFINITY, 0);
    for axis in 0..3 {
        if ray.direction[axis] == 0.0 {
            continue;
        }
        let side = if ray.direction[axis] > 0.0 { 0.5 } else { -0.5 };
        let leave = ray.crossing(axis, f64::from(index[axis]) + side);
        if leave < out.0 {
            out = (leave, axis);
        }
    }
    out
}
