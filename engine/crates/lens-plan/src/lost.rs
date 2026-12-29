//! Channels that cannot be loaded.
//!
//! No viewport waits for one of which it has nothing: as soon as something of it has failed, and
//! until something of it is there, however far somebody goes meanwhile.

use crate::{atlas::BrickId, blocks::Blocks, loading::Loader, scene::Scene};

/// A channel that is lost in a viewport: the number of the viewport and that of the channel.
pub(crate) type Lost = (u32, u32);

/// Those of these channels that are lost, for each viewport. `before` were lost already.
pub(crate) fn lost(
    channels: &[u32],
    before: &[Lost],
    scenes: &[Scene<'_>],
    is_there: impl Fn(&BrickId) -> bool,
    (loader, blocks): (&Loader, Blocks<'_>),
) -> Vec<Lost> {
    if before.is_empty() && loader.is_well() {
        // Nearly always. To look at everything in sight takes as long as the rest of a plan.
        return Vec::new();
    }
    let has_failed = |id: BrickId| loader.has_failed(&blocks.block_of(id));
    let is_lost = |scene: &Scene<'_>, channel: u32| {
        let in_sight = || scene.every_level(channel);
        // Out of sight nothing is missing.
        scene.has_data()
            && !in_sight().any(|id| is_there(&id))
            && (before.contains(&(scene.viewport.id, channel)) || in_sight().any(has_failed))
    };
    let mut lost = Vec::new();
    for scene in scenes {
        let here = channels.iter().filter(|channel| is_lost(scene, **channel));
        lost.extend(here.map(|channel| (scene.viewport.id, *channel)));
    }
    lost
}

/// The channels that a viewport shows or waits for: all but the lost ones, or all of them if all
/// are lost.
pub(crate) fn without(channels: &[u32], lost: &[Lost], scene: &Scene<'_>) -> Vec<u32> {
    let is_here = |channel: &u32| !lost.contains(&(scene.viewport.id, *channel));
    let rest: Vec<u32> = channels.iter().copied().filter(is_here).collect();
    if rest.is_empty() { channels.to_vec() } else { rest }
}
