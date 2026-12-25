//! Coarser levels for data that has none. `docs/picture.md`, "Coarser levels that we
//! write", in code.
//!
//! Every sample of every level is computed from level 0, never from the level before.
//! Rounding errors therefore do not add up, and a sample means the same in every level.

use std::collections::BTreeMap;

use glam::{DVec3, UVec3};

use crate::{average::Average, geometry::LevelGeometry, voxel::VoxelType};

/// An axis is halved if its samples are at most this many times as far apart as those of
/// the finest axis.
const EVEN: f64 = 1.5;

/// The level-0 samples per sample of each level, finest first. The first level is the data
/// itself, the last one has at most `largest` samples along its longest axis.
#[must_use]
pub fn factors(size: UVec3, spacing: DVec3, largest: u32) -> Vec<UVec3> {
    let mut factor = UVec3::ONE;
    let mut out = vec![factor];
    loop {
        let level = LevelGeometry::averaged(size, factor).size;
        if level.max_element() <= largest.max(1) {
            return out;
        }
        let distance = spacing * factor.as_dvec3();
        let can_shrink = level.cmpgt(UVec3::ONE);
        let finest = (0..3)
            .filter(|&axis| can_shrink.test(axis))
            .map(|axis| distance[axis])
            .fold(f64::INFINITY, f64::min);
        for axis in 0..3 {
            if can_shrink.test(axis) && distance[axis] <= EVEN * finest {
                factor[axis] *= 2;
            }
        }
        out.push(factor);
    }
}

/// The average of the samples that one sample of a coarser level covers, as the sample type
/// stores it. Samples without a value are `None`.
#[must_use]
pub fn average(voxel: VoxelType, samples: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let mut average = Average::default();
    for sample in samples {
        average.add(1.0, sample);
    }
    average.finish().map(|value| match voxel {
        VoxelType::F32 => value,
        _ => (value + 0.5).floor(),
    })
}

/// The label that most of the samples have, the smallest of them on a tie. 0, the empty
/// label, if there are no samples.
#[must_use]
pub fn most_frequent(labels: impl Iterator<Item = u32>) -> u32 {
    let mut counts = BTreeMap::new();
    for label in labels {
        *counts.entry(label).or_insert(0_u32) += 1;
    }
    // The first of the largest counts, in ascending order of labels.
    let mut best = (0, 0);
    for (label, count) in counts {
        if count > best.1 {
            best = (label, count);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn even_samples_are_halved_on_every_axis() {
        let factors = factors(UVec3::new(500, 300, 200), DVec3::ONE, 64);
        assert_eq!(factors, [1, 2, 4, 8].map(UVec3::splat));
    }

    #[test]
    fn thick_slices_are_kept_until_the_others_have_caught_up() {
        let factors = factors(UVec3::new(512, 512, 60), DVec3::new(0.7, 0.7, 5.0), 32);
        let expected = [(1, 1), (2, 1), (4, 1), (8, 1), (16, 2)];
        assert_eq!(factors, expected.map(|(xy, z)| UVec3::new(xy, xy, z)));
    }

    #[test]
    fn a_single_plane_does_not_decide_about_the_others() {
        // The distance between planes means nothing if there is only one.
        let factors = factors(UVec3::new(1000, 600, 1), DVec3::new(4.0, 4.0, 1.0), 256);
        assert_eq!(factors, [1, 2, 4].map(|f| UVec3::new(f, f, 1)));
    }

    #[test]
    fn whole_numbers_are_rounded_once_halves_up() {
        let mean = |voxel, codes: &[f64]| average(voxel, codes.iter().map(|&c| Some(c)));
        assert_eq!(mean(VoxelType::U8, &[1.0, 2.0]), Some(2.0));
        assert_eq!(mean(VoxelType::I16, &[-1.0, -2.0]), Some(-1.0));
        assert_eq!(mean(VoxelType::I16, &[-3.0, -3.0, -4.0]), Some(-3.0));
        assert_eq!(mean(VoxelType::F32, &[1.0, 2.0]), Some(1.5));
        assert_eq!(average(VoxelType::U8, [Some(9.0), None, None].into_iter()), None);
        assert_eq!(average(VoxelType::U8, [Some(9.0), None].into_iter()), Some(9.0));
    }

    #[test]
    fn labels_are_chosen_and_never_mixed() {
        assert_eq!(most_frequent([4, 2, 4, 2, 9].into_iter()), 2);
        assert_eq!(most_frequent([0, 0, 7].into_iter()), 0);
        assert_eq!(most_frequent([7, 7, 0].into_iter()), 7);
        assert_eq!(most_frequent(std::iter::empty()), 0);
    }

    proptest! {
        #[test]
        fn every_file_gets_a_small_last_level(
            x in 1_u32..200_000, y in 1_u32..200_000, z in 1_u32..5000,
            sx in 0.01_f64..100.0, sz in 0.01_f64..100.0, largest in 1_u32..1000,
        ) {
            let size = UVec3::new(x, y, z);
            let factors = factors(size, DVec3::new(sx, sx, sz), largest);
            let last = LevelGeometry::averaged(size, *factors.last().unwrap());
            prop_assert!(last.size.max_element() <= largest);
            for pair in factors.windows(2) {
                prop_assert!(pair[1].cmpge(pair[0]).all() && pair[1] != pair[0]);
            }
        }
    }
}
