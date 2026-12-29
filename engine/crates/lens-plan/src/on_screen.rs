//! The channels on screen while others load.
//!
//! A slice looks empty where one of its channels has a hole, and so does a volume whose channels
//! are mixed along the rays. A channel that is not there would hide the others. Every viewport goes
//! by what it has itself. If one of them has to wait for a part of the file, or never gets it, the
//! pictures beside it stay as they are.

use lens_core::Axis;

use crate::{atlas::BrickId, scene::Scene};

/// What tells a picture from the others: the viewport, the time point and the slice.
pub(crate) type Picture = (u32, u32, Option<(Axis, i32)>);

/// What is seen in one viewport.
#[derive(Debug)]
pub(crate) struct OnScreen {
    picture: Picture,
    /// Those that do not hide others, or did not when they appeared.
    seen: Vec<u32>,
    /// Those that are drawn.
    pub(crate) channels: Vec<u32>,
}

impl OnScreen {
    /// Decides which of these channels are drawn. Each appears once it is there without holes, and
    /// then stays, even if a movement of the camera uncovers one. A brick that will never arrive is
    /// not worth waiting for, so it `is_over` for that one too.
    pub(crate) fn new(
        scene: &Scene<'_>,
        channels: &[u32],
        before: &[Self],
        is_there: impl Fn(&BrickId) -> bool,
        is_over: impl Fn(&BrickId) -> bool,
    ) -> Self {
        let picture = scene.picture();
        let before = before.iter().find(|one| one.shows(scene));
        let before = before.map_or(&[][..], |one| &one.seen);
        if !scene.can_hide() {
            return Self { picture, seen: before.to_vec(), channels: channels.to_vec() };
        }
        let is_seen = |channel: &u32| {
            scene.has_part(*channel, &is_there)
                && (before.contains(channel) || scene.covers(*channel, &is_over))
        };
        let mut seen: Vec<u32> = channels.iter().copied().filter(is_seen).collect();
        // A place may be complete before the first channel is. It must not become empty again then.
        if seen.is_empty() && scene.has_place(channels, &is_there) {
            seen = channels.to_vec();
        }
        // Where nothing is seen yet, holes tell where something will be.
        let channels = if seen.is_empty() { channels.to_vec() } else { seen.clone() };
        Self { picture, seen, channels }
    }

    /// Whether this is the picture of a scene.
    pub(crate) fn shows(&self, scene: &Scene<'_>) -> bool {
        self.picture == scene.picture()
    }
}
