//! "Cut faces" of a volume in `docs/picture.md`.

use lens_core::glam::DVec3;

use crate::{Samples, planes::Ray, volume::Volume};

impl<S: Samples> Volume<'_, S> {
    /// The slice that a cut exposes where the ray enters the box. `None` if the ray does not
    /// enter through a cut, or if no channel has a value there.
    pub(crate) fn cut_face(&self, ray: &Ray) -> Option<DVec3> {
        if !self.style.cut_faces {
            return None;
        }
        let axis = ray.side?.index();
        let [lower, upper] = self.visible.exposed[axis];
        let layer = if ray.direction[axis] > 0.0 { lower } else { upper }?;
        let mut q = ray.at(ray.enter);
        q[axis] = f64::from(layer);
        self.channels.color(&self.values(q))
    }
}
