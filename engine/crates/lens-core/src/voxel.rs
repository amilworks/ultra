//! How samples are stored in bricks.

use serde::{Deserialize, Serialize};

use crate::{color::label_of, num};

/// The value that stands for "no data" in an [`VoxelType::F32`] brick.
///
/// WGSL lets a compiler assume that NaN never occurs, so a shader cannot test for
/// it reliably. Decoding therefore replaces every non-finite sample by this
/// finite number, and shaders compare against [`MISSING_THRESHOLD_F32`].
pub const MISSING_F32: f32 = f32::MAX;

/// Samples at or above this are "no data" in an [`VoxelType::F32`] brick.
pub const MISSING_THRESHOLD_F32: f32 = 3.4e38;

/// The sample types a brick can hold.
///
/// Sources come in more types than this. `lens-data` converts them on decode and
/// records whether the conversion was exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VoxelType {
    /// Unsigned 8 bit.
    U8,
    /// Unsigned 16 bit.
    U16,
    /// Signed 16 bit.
    I16,
    /// Unsigned 32 bit. Used for label images, where every bit matters.
    U32,
    /// 32-bit float.
    F32,
}

impl VoxelType {
    /// Bytes per sample.
    #[must_use]
    pub const fn size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::F32 => 4,
        }
    }

    /// The smallest and largest code the type can hold. For floats this is the
    /// range of real data, which excludes [`MISSING_F32`].
    #[must_use]
    pub const fn code_range(self) -> (f64, f64) {
        match self {
            Self::U8 => (0.0, 255.0),
            Self::U16 => (0.0, 65_535.0),
            Self::I16 => (-32_768.0, 32_767.0),
            Self::U32 => (0.0, 4_294_967_295.0),
            Self::F32 => (-3.4e38, 3.4e38),
        }
    }

    /// The code for "no data" as a sample of this type has it, from the one in the file. A label
    /// below 0 keeps its 32 bits. Floats have the nearest number, but their bricks hold
    /// [`MISSING_F32`] in its place.
    #[must_use]
    pub fn no_data(self, code: f64) -> f64 {
        match self {
            Self::U8 | Self::U16 | Self::I16 => code,
            Self::U32 => label_of(code).into(),
            Self::F32 => num::narrow(code).into(),
        }
    }

    /// Reads the sample at `index` from little-endian bytes. `None` when it lies
    /// outside the slice or is marked as no data.
    #[must_use]
    pub fn read(self, bytes: &[u8], index: usize) -> Option<f64> {
        let size = self.size();
        let start = index.checked_mul(size)?;
        let raw = bytes.get(start..start.checked_add(size)?)?;
        Some(match self {
            Self::U8 => f64::from(*raw.first()?),
            Self::U16 => f64::from(u16::from_le_bytes(raw.try_into().ok()?)),
            Self::I16 => f64::from(i16::from_le_bytes(raw.try_into().ok()?)),
            Self::U32 => f64::from(u32::from_le_bytes(raw.try_into().ok()?)),
            Self::F32 => {
                let value = f32::from_le_bytes(raw.try_into().ok()?);
                if !value.is_finite() || value.abs() >= MISSING_THRESHOLD_F32 {
                    return None;
                }
                f64::from(value)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_declared_type_decides_what_bytes_mean() {
        // Contract C1: the same four bytes are two different numbers.
        let bytes = [0x01, 0x00, 0x80, 0x3F];
        assert_eq!(VoxelType::U32.read(&bytes, 0), Some(1_065_353_217.0));
        assert_eq!(VoxelType::F32.read(&bytes, 0), Some(f64::from(1.000_000_1_f32)));
    }

    #[test]
    fn missing_floats_have_no_value() {
        let mut bytes = Vec::new();
        for value in [f32::NAN, f32::INFINITY, MISSING_F32, -MISSING_F32, 2.5] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let read: Vec<_> = (0..6).map(|i| VoxelType::F32.read(&bytes, i)).collect();
        assert_eq!(read, [None, None, None, None, Some(2.5), None]);
    }

    #[test]
    fn a_missing_sample_has_the_code_of_the_file_in_its_own_type() {
        // Contract C16.
        let code = |voxel: VoxelType, code| Some(voxel.no_data(code));
        assert_eq!(code(VoxelType::I16, -9999.0), Some(-9999.0));
        assert_eq!(code(VoxelType::F32, -9999.1), Some(f64::from(-9999.1_f32)));
        // As every label below 0.
        let bits = (-9999_i32).to_le_bytes();
        assert_eq!(code(VoxelType::U32, -9999.0), VoxelType::U32.read(&bits, 0));
        assert_eq!(code(VoxelType::U32, 7.0), Some(7.0));
        // However far away the code of a 64-bit file is, it does not become label 0.
        for far in [-2_f64.powi(63), -2_f64.powi(32), 2_f64.powi(64)] {
            assert_ne!(code(VoxelType::U32, far), Some(0.0), "{far}");
        }
    }

    #[test]
    fn signed_samples_keep_their_sign() {
        let bytes = (-1024_i16).to_le_bytes();
        assert_eq!(VoxelType::I16.read(&bytes, 0), Some(-1024.0));
    }
}
