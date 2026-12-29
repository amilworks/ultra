//! "Light" of a volume in `docs/picture.md`.

use lens_core::glam::DVec3;

use crate::{Samples, channels::Channel, planes::Ray, volume::Volume};

/// The change of brightness over the finest sample distance at which the light has half of
/// its effect. Where the data is flatter, the direction of its gradient is mostly noise.
const FLAT: f64 = 0.01;

impl<S: Samples> Volume<'_, S> {
    /// The light on a channel at a position.
    pub(crate) fn light(&self, ray: &Ray, q: DVec3, channel: &Channel) -> f64 {
        self.light_on(ray, q, channel.tone.window.gain(), |q| {
            self.value(channel.number, q).unwrap_or(channel.dark())
        })
    }

    /// The light on any quantity that has a value everywhere. It comes from the viewer.
    pub(crate) fn light_on(
        &self,
        ray: &Ray,
        q: DVec3,
        gain: f64,
        value: impl Fn(DVec3) -> f64,
    ) -> f64 {
        let slope = |step: DVec3| (value(q + step) - value(q - step)) / 2.0;
        let gradient = DVec3::new(slope(DVec3::X), slope(DVec3::Y), slope(DVec3::Z));
        let gradient = self.gradient_to_world * gradient;
        let length = gradient.length();
        if length == 0.0 {
            return 1.0;
        }
        let m = length * gain * self.finest;
        let w = m * m / (m * m + FLAT * FLAT);
        let facing = (gradient.dot(ray.view) / length).abs();
        1.0 - 0.7 * self.style.lighting * w * (1.0 - facing)
    }
}
