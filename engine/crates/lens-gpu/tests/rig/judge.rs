//! Compares a picture with the reference, and tells rounding from mistakes.
//!
//! A ray that grazes an edge can fall on either side of it: a GPU calculates with 32 bits, the
//! reference with 64. So where the two differ, the reference's camera is moved by a thousandth
//! of a sample. A difference counts if the reference shows nothing like it from any of these
//! places. That is far stricter than a share of pixels that may be wrong.

use std::cmp::Reverse;

use lens_core::{
    Semantics, SourceInfo,
    camera::{Extent, VolumeCamera},
    glam::UVec2,
    picture::Picture,
    view::{Camera, View, VolumeMode},
};
use lens_cpu::Shot;
use lens_testkit::{BACKGROUND, PENDING, Phantom, save};

/// How far the camera is moved, in samples. The rounding errors of a GPU are smaller.
const NUDGE: f64 = 1.0 / 1024.0;

/// What a picture should show.
#[derive(Clone, Copy)]
pub(crate) struct Expected<'a> {
    pub(crate) phantom: &'a Phantom,
    pub(crate) view: &'a View,
    pub(crate) camera: Camera,
    pub(crate) extent: Extent,
    pub(crate) level: u32,
    /// Allowed difference of a component, of 255.
    pub(crate) limit: u8,
}

/// The allowed difference that `docs/picture.md` states for a scene.
pub(crate) fn limit(info: &SourceInfo, view: &View, camera: &Camera) -> u8 {
    let labels = info.semantics == Semantics::Labels;
    // A picture in colour is not drawn in every mode that is asked for.
    match (camera, view.for_source(info).0.volume.mode) {
        (Camera::Plane(_), _) => u8::from(!labels),
        (Camera::Volume(_), VolumeMode::Maximum | VolumeMode::Mean) if !labels => 1,
        (Camera::Volume(_), _) => 2,
    }
}

impl Expected<'_> {
    fn picture(&self, camera: &Camera) -> Picture {
        Shot {
            info: &self.phantom.info,
            samples: self.phantom,
            view: self.view,
            camera,
            extent: self.extent,
            level: self.level,
            background: BACKGROUND,
            pending: PENDING,
        }
        .render()
    }

    /// Says what is wrong with a picture, and saves both for comparison.
    pub(crate) fn judge(&self, name: &str, actual: &Picture) -> Result<(), String> {
        let expected = self.picture(&self.camera);
        if expected.size() != actual.size() {
            return Err(format!("the size is {}, not {}", actual.size(), expected.size()));
        }
        let limit = self.limit;
        let suspects: Vec<UVec2> =
            pixels(actual).filter(|&p| apart(&[&expected], actual, p) > limit).collect();
        if suspects.is_empty() {
            return Ok(());
        }
        let nudged: Vec<Picture> = nudges(&self.camera, &self.phantom.info, self.level)
            .iter()
            .map(|camera| self.picture(camera))
            .collect();
        let all: Vec<&Picture> = std::iter::once(&expected).chain(&nudged).collect();
        let wrong = suspects.iter().map(|&p| (apart(&all, actual, p), p));
        let mut wrong: Vec<_> = wrong.filter(|(far, _)| *far > limit).collect();
        if wrong.is_empty() {
            return Ok(());
        }
        save(&format!("{name}-expected"), &expected);
        save(&format!("{name}-actual"), actual);
        wrong.sort_by_key(|(far, _)| Reverse(*far));
        // Enough to see a pattern on a machine that nobody can sit down at.
        let worst = wrong.iter().take(30).map(|(far, at)| {
            let of = |picture: &Picture| picture.get(at.x, at.y).unwrap();
            format!("{at} by {far}: {:?}, not {:?}", of(actual), of(&expected))
        });
        Err(format!(
            "{} of {} pixels are wrong:\n      {}",
            wrong.len(),
            expected.pixels().len(),
            worst.collect::<Vec<_>>().join("\n      "),
        ))
    }
}

fn pixels(picture: &Picture) -> impl Iterator<Item = UVec2> + use<> {
    let size = picture.size();
    (0..size.y).flat_map(move |y| (0..size.x).map(move |x| UVec2::new(x, y)))
}

/// How far a pixel is outside of what the expected pictures show there.
fn apart(expected: &[&Picture], actual: &Picture, at: UVec2) -> u8 {
    let found = actual.get(at.x, at.y).unwrap();
    let all: Vec<[u8; 4]> = expected.iter().map(|p| p.get(at.x, at.y).unwrap()).collect();
    (0..4)
        .map(|i| {
            let low = all.iter().map(|color| color[i]).min().unwrap();
            let high = all.iter().map(|color| color[i]).max().unwrap();
            low.saturating_sub(found[i]).max(found[i].saturating_sub(high))
        })
        .max()
        .unwrap()
}

/// Cameras that are moved a little to all sides. None for slices: they are calculated with
/// whole numbers and must be right.
fn nudges(camera: &Camera, info: &SourceInfo, level: u32) -> Vec<Camera> {
    let Camera::Volume(volume) = camera else { return Vec::new() };
    let scale = info.levels[level as usize].geometry.scale.min_element();
    let step = NUDGE * scale * info.space.finest_spacing();
    let [right, down, forward] = volume.basis();
    let ways = [right, down, right + down, right - down, forward];
    let ways = ways.iter().flat_map(|&way| [way, -way, way / 2.0, -way / 2.0]);
    ways.map(|way| Camera::Volume(VolumeCamera { center: volume.center + way * step, ..*volume }))
        .collect()
}
