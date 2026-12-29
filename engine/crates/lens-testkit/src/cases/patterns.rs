//! What the scenes are made of: functions from a place to a brightness from 0 to 1.

use lens_core::{
    VoxelType,
    glam::{DVec3, UVec3},
};

use crate::{At, Dice, Recipe};

/// One channel of this type and size, with one level.
pub(super) fn recipe(voxel: VoxelType, size: [u32; 3]) -> Recipe {
    Recipe { size: size.into(), voxel, ..Recipe::default() }
}

/// A random number for every sample.
pub(super) fn noise(at: At) -> f64 {
    dice(at, UVec3::ONE).unit()
}

/// The same dice for every sample in a block of this size.
fn dice(at: At, block: UVec3) -> Dice {
    let UVec3 { x, y, z } = at.index / block;
    let set = u64::from(at.time) << 4 | u64::from(at.channel);
    Dice(set << 58 ^ u64::from(x) << 40 ^ u64::from(y) << 20 ^ u64::from(z))
}

/// Smooth hills in all directions.
pub(super) fn hills(at: At) -> f64 {
    let p = at.index.as_dvec3();
    let shift = f64::from(at.channel) * 2.1 + f64::from(at.time);
    let across = (p.x / 5.3 + shift).sin() * (p.y / 4.1 - shift).cos();
    let along = (p.z / 3.7 + p.x / 9.1 + shift).sin();
    0.5 + (across + along) / 4.0
}

/// Hills with some noise.
pub(super) fn rough_hills(at: At) -> f64 {
    0.8 * hills(at) + 0.2 * noise(at)
}

/// A quarter of the blocks of 5 × 4 × 3 samples have no value.
pub(super) fn with_holes(at: At, value: f64) -> f64 {
    if dice(at, UVec3::new(5, 4, 3)).chance(0.25) { f64::NAN } else { value }
}

/// The letter F, to see which way is up. `right` and `down` run from 0 to 1.
pub(super) fn letter(right: f64, down: f64) -> f64 {
    let stroke =
        |r: [f64; 2], d: [f64; 2]| (r[0]..r[1]).contains(&right) && (d[0]..d[1]).contains(&down);
    let is_letter = stroke([0.2, 0.36], [0.1, 0.9])
        || stroke([0.2, 0.8], [0.1, 0.27])
        || stroke([0.2, 0.6], [0.43, 0.57]);
    if is_letter { 0.9 } else { 0.1 + 0.2 * right }
}

/// A head in patient coordinates from -1 to 1. The nose points to the front, the neck to the
/// feet, and a bright ball marks the patient's left.
pub(super) fn head(p: DVec3) -> f64 {
    let is_near = |center: [f64; 3], radius: f64| (p - DVec3::from(center)).length() < radius;
    let is_neck = p.z < -0.4 && p.x.hypot(p.y + 0.1) < 0.3;
    if is_near([-0.4, 0.1, 0.1], 0.2) {
        1.0
    } else if is_near([0.0, 0.8, 0.0], 0.18) {
        0.75
    } else if is_neck || (p / DVec3::new(0.7, 0.8, 0.8)).length() < 1.0 {
        0.4
    } else {
        0.05
    }
}

/// Labels: cells with wavy borders. One in four is empty.
pub(super) fn cell(at: At, width: f64) -> u32 {
    let p = at.index.as_dvec3();
    let wave = DVec3::new((p.y / 4.0).sin(), (p.z / 3.0).sin(), (p.x / 5.0).sin());
    let cell = ((p + wave * 1.5) / width).floor() + 8.0;
    let mut dice = Dice(0);
    for n in cell.to_array() {
        dice = Dice(dice.roll() ^ n.to_bits());
    }
    if dice.chance(0.25) { 0 } else { u32::try_from(dice.between(1, 600)).unwrap() }
}
