//! Single values, exactly as they are stored.

use std::collections::BTreeSet;

use lens_core::{Axis, SourceInfo, glam::UVec3, num, voxel::MISSING_THRESHOLD_F32};
use serde::{Deserialize, Serialize};

use crate::{
    chunk::Samples,
    grid::{ChunkId, Grid, Region},
    zarr::{DataType, f16_value},
};

/// The value of one sample in one channel.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Value {
    /// The stored number, with all its digits. `None` if the sample has no value.
    pub code: Option<String>,
    /// The number in the channel's unit.
    pub physical: Option<f64>,
}

/// Reads one sample in several channels.
#[derive(Debug)]
pub(crate) struct Probe {
    /// The sample in each channel, and its value once it is known.
    values: Vec<(Region, Value)>,
}

impl Probe {
    /// Says which chunks are needed. `None` if there is no such sample.
    pub(crate) fn new(
        info: &SourceInfo,
        grid: &Grid,
        time: u32,
        index: UVec3,
        channels: &[u32],
    ) -> Option<(BTreeSet<ChunkId>, Self)> {
        let region = |&channel: &u32| {
            let at = [time, channel, index.z, index.y, index.x];
            let is_inside = at.iter().zip(grid.size).all(|(&i, size)| i < size)
                && (channel as usize) < info.channels.len();
            is_inside.then(|| (Region(at.map(|i| i..i + 1)), Value::default()))
        };
        let values: Vec<_> = channels.iter().map(region).collect::<Option<_>>()?;
        let chunks = values.iter().flat_map(|(region, _)| grid.chunks(region)).collect();
        (!values.is_empty()).then_some((chunks, Self { values }))
    }

    pub(crate) fn add(&mut self, chunk: &Samples<'_>) {
        let extent = chunk.grid.extent(chunk.chunk);
        for (region, value) in &mut self.values {
            if !region.intersect(&extent).is_empty() {
                *value = read(chunk, region).unwrap_or_default();
            }
        }
    }

    pub(crate) fn finish(self) -> Vec<Value> {
        self.values.into_iter().map(|(_, value)| value).collect()
    }
}

/// The value of the one sample in `region`.
fn read(chunk: &Samples<'_>, region: &Region) -> Option<Value> {
    let number = Number::read(chunk, chunk.place(region, Axis::ALL).first)?;
    let code = number.value(chunk.info)?;
    let Region([_, channel, ..]) = region;
    let scale = chunk.info.channels.get(channel.start as usize)?.scale;
    Some(Value { code: Some(number.text()), physical: scale.physical(code) })
}

/// A stored number of any type.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Number {
    Whole(i128),
    Half(f64),
    Single(f32),
    Double(f64),
}

impl Number {
    /// The sample at a place in a chunk.
    pub(crate) fn read(chunk: &Samples<'_>, at: usize) -> Option<Self> {
        let size = chunk.data_type.size();
        let start = at.checked_mul(size)?;
        let bytes = chunk.bytes.get(start..start.checked_add(size)?)?;
        macro_rules! number {
            ($type:ty) => {
                <$type>::from_le_bytes(bytes.try_into().ok()?)
            };
        }
        Some(match chunk.data_type {
            DataType::Bool => Self::Whole((number!(u8) != 0).into()),
            DataType::U8 => Self::Whole(number!(u8).into()),
            DataType::I8 => Self::Whole(number!(i8).into()),
            DataType::U16 => Self::Whole(number!(u16).into()),
            DataType::I16 => Self::Whole(number!(i16).into()),
            DataType::U32 => Self::Whole(number!(u32).into()),
            DataType::I32 => Self::Whole(number!(i32).into()),
            DataType::U64 => Self::Whole(number!(u64).into()),
            DataType::I64 => Self::Whole(number!(i64).into()),
            DataType::F16 => Self::Half(f16_value(number!(u16))),
            DataType::F32 => Self::Single(number!(f32)),
            DataType::F64 => Self::Double(number!(f64)),
        })
    }

    /// The code, unless the number stands for "no data".
    #[expect(clippy::cast_precision_loss, reason = "the text keeps every digit")]
    pub(crate) fn value(self, info: &SourceInfo) -> Option<f64> {
        // The file cannot hold its own code for "no data" more exactly than its samples.
        // `samples.rs` compares in the same way.
        let short = info.no_data.map(|code| num::narrow(code).into());
        let (code, no_data) = match self {
            Self::Whole(value) => (value as f64, info.no_data),
            Self::Half(value) => (value, short),
            Self::Single(value) => (value.into(), short),
            Self::Double(value) => (value, info.no_data),
        };
        // The largest numbers there are stand for "no data" too.
        let has_value = code.abs() < f64::from(MISSING_THRESHOLD_F32) && no_data != Some(code);
        has_value.then_some(code)
    }

    /// The shortest text that names this number and no other of its type.
    fn text(self) -> String {
        match self {
            Self::Whole(value) => value.to_string(),
            Self::Single(value) => value.to_string(),
            Self::Half(value) => num::narrow(value).to_string(),
            Self::Double(value) => value.to_string(),
        }
    }
}
