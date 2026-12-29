//! Maps whose keys are a few small numbers, such as the place of a brick.
//!
//! A plan looks thousands of them up. The hash function of the standard library withstands keys
//! that somebody has chosen so that they collide, and then takes a third of the time of a plan.
//! These keys are places next to each other in a grid. Nobody can choose others.

use std::{
    collections::{HashMap, HashSet},
    hash::{BuildHasher, BuildHasherDefault, Hash, Hasher},
};

pub(crate) type QuickMap<K, V> = HashMap<K, V, BuildHasherDefault<QuickHasher>>;
pub(crate) type QuickSet<K> = HashSet<K, BuildHasherDefault<QuickHasher>>;

/// A number that looks like chance, but is always the same for the same key.
pub(crate) fn hash(key: impl Hash) -> u64 {
    BuildHasherDefault::<QuickHasher>::default().hash_one(key)
}

/// Adds and multiplies, one number after the other.
#[derive(Debug, Default)]
pub(crate) struct QuickHasher(u64);

impl QuickHasher {
    /// 2⁶⁴ divided by the golden ratio: an odd number without a pattern.
    const FACTOR: u64 = 0x9e37_79b9_7f4a_7c15;

    fn add(&mut self, number: u64) {
        self.0 = self.0.wrapping_add(number).wrapping_mul(Self::FACTOR);
    }
}

impl Hasher for QuickHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (numbers, rest) = bytes.as_chunks();
        numbers.iter().for_each(|number| self.add(u64::from_le_bytes(*number)));
        if !rest.is_empty() {
            let mut number = [0; 8];
            number.iter_mut().zip(rest).for_each(|(to, from)| *to = *from);
            self.add(u64::from_le_bytes(number));
        }
    }

    fn write_u8(&mut self, number: u8) {
        self.add(u64::from(number));
    }

    fn write_u32(&mut self, number: u32) {
        self.add(u64::from(number));
    }

    fn write_u64(&mut self, number: u64) {
        self.add(number);
    }

    fn write_usize(&mut self, number: usize) {
        self.add(number as u64);
    }

    fn finish(&self) -> u64 {
        // The upper half of a product depends on more digits than the lower one. Maps look at
        // both ends of a number, and with 32-bit addresses only at the lower half.
        self.0 ^ (self.0 >> 32)
    }
}

#[cfg(test)]
mod tests {
    use lens_core::{Axis, BrickKey, BrickShape};

    use super::*;

    #[test]
    fn neighbours_are_spread_over_a_map() {
        let mut hashes = Vec::new();
        for brick in [BrickShape::CUBE, BrickShape::planar(Axis::Z)] {
            for at in 0..4096_u32 {
                let coord = [at % 32, at / 32 % 16, at / 512];
                for (time, channel, level) in [(0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)] {
                    hashes.push(hash((brick, BrickKey { time, channel, level, coord })));
                }
            }
        }
        // A map looks for a place with the lower digits, and tells its keys apart by the first
        // ones of a number as long as an address. By chance, 63 % of the places are taken.
        let taken = |place: &dyn Fn(u64) -> u64| {
            let mut places: Vec<u64> = hashes.iter().map(|hash| place(*hash)).collect();
            places.sort_unstable();
            places.dedup();
            places.len()
        };
        assert_eq!(hashes.len(), 1 << 15);
        assert!(taken(&|hash| hash % (1 << 15)) > 20_000);
        for first_digits in [32 - 7, 64 - 7] {
            assert!(taken(&|hash| (hash >> first_digits) % 128 + hash % 256 * 128) > 20_000);
        }
    }
}
