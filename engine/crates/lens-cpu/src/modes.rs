//! What a ray shows: "Mode" of a volume in `docs/picture.md`.

use lens_core::{
    glam::DVec3,
    num,
    view::{View, VolumeStyle},
};

use crate::{
    Samples,
    channels::{Channel, Codes, Mean},
    planes::{Plane, Ray},
    volume::Volume,
};

/// The distance between planes: every layer of samples and the middle between layers.
const HALF_LAYERS: f64 = 0.5;
/// The distance between planes for *Mean*: every layer.
const LAYERS: f64 = 1.0;

impl<S: Samples> Volume<'_, S> {
    /// *Maximum*, over all rays of a pixel. `None` if there is no value on them.
    pub(crate) fn maximum(&self, rays: impl Iterator<Item = Ray>) -> Option<DVec3> {
        let mut largest = Codes::default();
        for ray in rays {
            for plane in ray.planes(HALF_LAYERS) {
                for (channel, largest) in self.channels.iter().zip(&mut largest) {
                    let Some(code) = self.value(channel.number, plane.q) else { continue };
                    *largest = Some(largest.map_or(code, |other| channel.larger(other, code)));
                }
            }
        }
        self.channels.color(&largest)
    }

    /// *Mean*, over all planes of all rays of a pixel. `None` if there is no value on them.
    pub(crate) fn mean(&self, rays: impl Iterator<Item = Ray>) -> Option<DVec3> {
        let mut means = [Mean::default(); View::MAX_CHANNELS];
        for ray in rays {
            for plane in ray.planes(LAYERS) {
                for (channel, mean) in self.channels.iter().zip(&mut means) {
                    if let Some(code) = self.value(channel.number, plane.q) {
                        mean.add(plane.length, code);
                    }
                }
            }
        }
        let codes: Codes = means.map(Mean::finish);
        self.channels.color(&codes)
    }

    /// *Composite*. `None` if no plane counts.
    pub(crate) fn composite(&self, ray: &Ray) -> Option<DVec3> {
        let VolumeStyle { density, floor, .. } = self.style;
        let mut planes = ray.planes(HALF_LAYERS).peekable();
        planes.peek()?;
        if let Some(face) = self.cut_face(ray) {
            return Some(face);
        }
        let (mut color, mut opacity) = (DVec3::ZERO, 0.0);
        // The light of the plane before, if it is clearly matter.
        let mut before = None;
        for Plane { q, length, on_layer } in planes {
            let light_before = before.take();
            let codes = self.values(q);
            let Some((n, channel)) = self.channels.brightest(&codes) else { continue };
            let Some(slice_color) = self.channels.color(&codes) else { continue };
            if n <= floor {
                continue;
            }
            // All matter is lit, however thin it is: a finer level has more planes, and each of
            // them adds less. Between two layers the light of the first one goes on.
            let own = || self.light(ray, q, channel);
            let light = if on_layer { own() } else { light_before.unwrap_or_else(own) };
            before = (n > floor + num::EDGE).then_some(light);

            let extinction = density * (n - floor) / (1.0 - floor);
            let weight = (1.0 - opacity) * (1.0 - (-extinction * length / self.finest).exp());
            color += weight * slice_color * light;
            opacity += weight;
            if opacity > 0.995 {
                break;
            }
        }
        Some(color + (1.0 - opacity) * self.background)
    }

    /// *Surface*. `None` if there is none on the ray.
    pub(crate) fn surface(&self, ray: &Ray) -> Option<DVec3> {
        let mut positions = ray.planes(HALF_LAYERS).map(|plane| plane.q);
        let mut before = positions.next()?;
        if self.channels.iter().any(|channel| self.reaches(channel, before)) {
            // The ray starts inside the object.
            return self.channels.color(&self.values(before));
        }
        for q in positions {
            let reached = self.channels.iter().filter(|channel| self.reaches(channel, q));
            let crossings = reached.map(|channel| (self.refine(channel, before, q), channel));
            // `min_by` keeps the first of several nearest ones.
            if let Some((s, channel)) = crossings.min_by(|a, b| a.0.total_cmp(&b.0)) {
                return Some(channel.color(1.0) * self.light(ray, before.lerp(q, s), channel));
            }
            before = q;
        }
        None
    }

    /// Whether a channel is as bright as the surface.
    fn reaches(&self, channel: &Channel, q: DVec3) -> bool {
        let code = self.value(channel.number, q);
        code.is_some_and(|code| channel.tone.apply(code) >= self.style.surface - num::EDGE)
    }

    /// Five bisections between a position outside of the surface and one inside: the part of
    /// the way after which the channel reaches it.
    fn refine(&self, channel: &Channel, outside: DVec3, inside: DVec3) -> f64 {
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..5 {
            let middle = f64::midpoint(low, high);
            if self.reaches(channel, outside.lerp(inside, middle)) {
                high = middle;
            } else {
                low = middle;
            }
        }
        high
    }
}
