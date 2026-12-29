//! Number conversions that say what they do when the value does not fit.
//!
//! `as` hides rounding, wrapping and saturation. The pure crates lint against it
//! and use these instead.

use glam::{DVec3, IVec3, UVec3};

/// `f64` to `f32`, rounding to nearest. This is the one place that narrows.
#[expect(clippy::cast_possible_truncation, reason = "rounding to nearest is the intent")]
#[must_use]
pub const fn narrow(value: f64) -> f32 {
    value as f32
}

/// A count as `f64`. Exact up to 2^53, far above any axis length or chunk size.
#[expect(clippy::cast_precision_loss, reason = "exact up to 2^53")]
#[must_use]
pub const fn count(value: u64) -> f64 {
    value as f64
}

/// The largest integer at or below `value`, limited to the range of `i32`.
/// NaN becomes 0.
#[expect(clippy::cast_possible_truncation, reason = "`as` saturates, which is the intent")]
#[must_use]
pub fn floor_i32(value: f64) -> i32 {
    value.floor() as i32
}

/// What is added to a number before it is compared with an edge: a part of a sample, or of the
/// way from black to white.
///
/// At whole zooms and in straight views, whole rows of pixels lie exactly on the edge
/// between two samples. Without this, rounding would decide there, differently on every
/// machine. It is no binary fraction, because positions are. See "Edges" in `docs/picture.md`.
pub const EDGE: f64 = 0.0019;

/// The sample that covers an index coordinate. A position on the edge between two samples
/// belongs to the upper one.
#[must_use]
pub fn nearest_sample(position: f64) -> i32 {
    floor_i32(position + 0.5 + EDGE)
}

/// The smallest integer at or above `value`, limited to the range of `u32`.
/// Negative values and NaN become 0.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "`as` saturates, which is the intent"
)]
#[must_use]
pub fn ceil_u32(value: f64) -> u32 {
    value.ceil() as u32
}

/// An unsigned size as `i32`, limited to `i32::MAX`.
#[must_use]
pub fn to_i32(value: u32) -> i32 {
    i32::try_from(value).unwrap_or(i32::MAX)
}

/// A non-negative `i32` as `u32`. Negative values become 0.
#[must_use]
pub fn to_u32(value: i32) -> u32 {
    u32::try_from(value).unwrap_or(0)
}

/// [`floor_i32`] on each component.
#[must_use]
pub fn floor_ivec3(value: DVec3) -> IVec3 {
    IVec3::new(floor_i32(value.x), floor_i32(value.y), floor_i32(value.z))
}

/// [`nearest_sample`] on each component.
#[must_use]
pub fn nearest_samples(position: DVec3) -> IVec3 {
    floor_ivec3(position + 0.5 + EDGE)
}

/// [`to_i32`] on each component.
#[must_use]
pub fn to_ivec3(value: UVec3) -> IVec3 {
    IVec3::new(to_i32(value.x), to_i32(value.y), to_i32(value.z))
}

/// [`to_u32`] on each component.
#[must_use]
pub fn to_uvec3(value: IVec3) -> UVec3 {
    UVec3::new(to_u32(value.x), to_u32(value.y), to_u32(value.z))
}

/// The number of elements in a box of this size.
#[must_use]
pub fn volume(size: UVec3) -> u64 {
    u64::from(size.x) * u64::from(size.y) * u64::from(size.z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_position_on_an_edge_belongs_to_the_upper_sample() {
        assert_eq!(nearest_sample(2.5), 3);
        assert_eq!(nearest_sample(-0.5), 0);
        assert_eq!(nearest_sample(-0.51), -1);
        // Rounding error of either sign does not matter.
        assert_eq!([2.5 - 1e-9, 2.5 + 1e-9].map(nearest_sample), [3, 3]);
        assert_eq!(nearest_samples(DVec3::new(0.0, 0.5, 1.4)), IVec3::new(0, 1, 1));
    }

    #[test]
    fn out_of_range_values_saturate() {
        assert_eq!(floor_i32(1e12), i32::MAX);
        assert_eq!(floor_i32(-1e12), i32::MIN);
        assert_eq!(floor_i32(f64::NAN), 0);
        assert_eq!(ceil_u32(-3.0), 0);
        assert_eq!(to_u32(-1), 0);
        assert_eq!(to_i32(u32::MAX), i32::MAX);
    }
}
