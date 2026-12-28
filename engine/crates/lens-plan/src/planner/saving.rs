//! How a phone loads less for slices beside other pictures.
//!
//! A slice takes hardly any memory, but it may cost all of a file. Many stores have their samples
//! in whole images and in no other chunks, and a slice across x needs a piece of every one of them.

use std::collections::BTreeMap;

use lens_core::view::Detail;

use crate::{report::Saving, scene::Scene};

/// Shows slices a level coarser, always the one that needs most of those that are meant, until all
/// of them together need at most `limit` samples. If the view asks for all of them, it only notes
/// which ones that would be.
pub(super) fn save(
    scenes: &mut [(usize, Scene<'_>)],
    limit: u64,
    is_meant: impl Fn(&Scene<'_>) -> bool,
) {
    let mut saved: Vec<Scene<'_>> = scenes.iter().map(|(_, scene)| scene.clone()).collect();
    while needed(&saved) > limit {
        let is_slice = |scene: &&mut Scene<'_>| scene.normal().is_some() && is_meant(scene);
        let can_save = saved.iter_mut().filter(is_slice).filter(|scene| scene.has_coarser());
        // Of several, the last one on the stage.
        let Some(largest) = can_save.max_by_key(|scene| scene.cost()) else { break };
        *largest = largest.coarser();
    }
    for ((_, scene), saved) in scenes.iter_mut().zip(saved) {
        if saved.level() == scene.level() {
            continue;
        }
        scene.saving = match scene.subject.view.slice_detail {
            Detail::Full => Some(Saving::Off),
            Detail::Screen => {
                *scene = saved;
                Some(Saving::On)
            }
        };
    }
}

/// Samples in the chunks that the wanted levels of all slices need together. They may share the
/// images of a file, so no level counts for more than all of it.
fn needed(scenes: &[Scene<'_>]) -> u64 {
    let mut samples: BTreeMap<u32, u64> = BTreeMap::new();
    for scene in scenes.iter().filter(|scene| scene.normal().is_some()) {
        let Some(level) = scene.level() else { continue };
        let sum = samples.entry(level).or_default();
        *sum = sum.saturating_add(scene.cost()).min(scene.cost_of_all(level));
    }
    samples.into_values().fold(0, u64::saturating_add)
}
