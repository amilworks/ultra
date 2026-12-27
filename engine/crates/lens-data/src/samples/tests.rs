use lens_testkit::Dice;
use proptest::prelude::*;

use super::*;
use crate::zarr::f16_value;

/// Every type of sample that files have, with the bricks it can go to.
const PAIRS: [(DataType, VoxelType); 16] = [
    (DataType::Bool, VoxelType::U8),
    (DataType::U8, VoxelType::U8),
    (DataType::I8, VoxelType::I16),
    (DataType::I16, VoxelType::I16),
    (DataType::U16, VoxelType::U16),
    (DataType::I32, VoxelType::U32),
    (DataType::U32, VoxelType::U32),
    (DataType::I64, VoxelType::U32),
    (DataType::U64, VoxelType::U32),
    (DataType::I32, VoxelType::F32),
    (DataType::U32, VoxelType::F32),
    (DataType::I64, VoxelType::F32),
    (DataType::U64, VoxelType::F32),
    (DataType::F16, VoxelType::F32),
    (DataType::F32, VoxelType::F32),
    (DataType::F64, VoxelType::F32),
];

/// A stored sample: any bits, a small number, or one of those that need care.
fn sample(dice: &mut Dice, data_type: DataType) -> Vec<u8> {
    let small = i8::try_from(dice.below(9)).unwrap() - 4;
    let special = dice.pick(&[f64::NAN, f64::INFINITY, -3.402_823_5e38, 1e39, -0.0, -9999.1]);
    let bytes = match (data_type, dice.below(9)) {
        (DataType::F16, 0) => vec![0, dice.pick(&[0x7c, 0x7e, 0x80, 0xfc])],
        (DataType::F16, 1..5) => vec![0, dice.pick(&[0x3c, 0xbc, 0x40, 0xc0])],
        (DataType::F32, 0) => num::narrow(special).to_le_bytes().to_vec(),
        (DataType::F64, 0) => special.to_le_bytes().to_vec(),
        (DataType::F32, 1..5) => f32::from(small).to_le_bytes().to_vec(),
        (DataType::F64, 1..5) => f64::from(small).to_le_bytes().to_vec(),
        (_, 1..5) => i64::from(small).to_le_bytes().to_vec(),
        _ => dice.roll().to_le_bytes().to_vec(),
    };
    bytes[..data_type.size()].to_vec()
}

/// The number that a stored sample stands for.
#[expect(clippy::cast_precision_loss, reason = "the nearest number is the right one")]
fn number(data_type: DataType, sample: &[u8]) -> f64 {
    macro_rules! read {
        ($type:ty) => {
            <$type>::from_le_bytes(sample.try_into().unwrap())
        };
    }
    match data_type {
        DataType::Bool => f64::from(u8::from(read!(u8) != 0)),
        DataType::I8 => read!(i8).into(),
        DataType::U8 => read!(u8).into(),
        DataType::I16 => read!(i16).into(),
        DataType::U16 => read!(u16).into(),
        DataType::I32 => read!(i32).into(),
        DataType::U32 => read!(u32).into(),
        DataType::I64 => read!(i64) as f64,
        DataType::U64 => read!(u64) as f64,
        DataType::F16 => f16_value(read!(u16)),
        DataType::F32 => read!(f32).into(),
        DataType::F64 => read!(f64),
    }
}

/// The number that a sample in a brick stands for.
fn found(voxel: VoxelType, sample: &[u8]) -> f64 {
    let data_type = match voxel {
        VoxelType::U8 => DataType::U8,
        VoxelType::U16 => DataType::U16,
        VoxelType::I16 => DataType::I16,
        VoxelType::U32 => DataType::U32,
        VoxelType::F32 => DataType::F32,
    };
    number(data_type, sample)
}

/// What a brick should hold for a stored sample. `None` if that has no value.
fn expected(converter: &Converter, sample: &[u8]) -> Option<f64> {
    let Converter { from, to, no_data } = *converter;
    let number = number(from, sample);
    if to == VoxelType::U32 {
        if no_data == Some(number) {
            return None;
        }
        let mut bytes = [0; 8];
        bytes[..sample.len()].copy_from_slice(sample);
        let label = u64::from_le_bytes(bytes);
        let short = (label >> 32) ^ (label & 0xffff_ffff);
        let short = num::count(if short == 0 && label != 0 { 1 } else { short });
        if no_data.map(|code| to.no_data(code)) != Some(short) {
            return Some(short);
        }
        // The missing labels have this number, so this one gets the next of its colour.
        return Some(if short > 255.0 { short - 255.0 } else { short + 255.0 });
    }
    let no_data = match from {
        // Such a file cannot hold the code more exactly than this.
        DataType::F16 | DataType::F32 => no_data.map(|code| num::narrow(code).into()),
        _ => no_data,
    };
    // Beyond that there is no room in a 32-bit float.
    let is_missing = no_data == Some(number) || number.is_nan() || number.abs() > 3.4e38;
    (!is_missing).then(|| f64::from(num::narrow(number)))
}

/// Puts a box into a larger buffer, whose fastest axis is the first one in `order`. Returns
/// its place and how many samples the buffer has.
fn placed(dice: &mut Dice, size: [usize; 3], order: [usize; 3]) -> (Place, usize) {
    let mut margin = || usize::try_from(dice.below(9).saturating_sub(6)).unwrap();
    let (mut place, mut step) = (Place { first: 0, steps: [0; 3] }, 1);
    for axis in order {
        let before = margin();
        place.steps[axis] = step;
        place.first += before * step;
        step *= before + size[axis] + margin();
    }
    (place, step)
}

/// The places of all samples of a box.
fn places(size: [usize; 3], place: Place) -> impl Iterator<Item = usize> {
    let [nx, ny, nz] = size;
    let [dx, dy, dz] = place.steps;
    (0..nx * ny * nz)
        .map(move |i| place.first + i % nx * dx + i / nx % ny * dy + i / (nx * ny) * dz)
}

proptest! {
    /// Whatever is fast in the loops, this is what they mean.
    #[test]
    fn a_box_is_copied_and_measured_as_if_sample_by_sample(seed: u64) {
        let mut dice = Dice(seed);
        let (from, to) = dice.pick(&PAIRS);
        // Shorter and longer than what the loops take at once.
        let row = dice.pick(&[4, 40, 400]);
        let size = [row, 6, 4].map(|most| usize::try_from(dice.between(1, most)).unwrap());
        let mut order = [0, 1, 2];
        dice.shuffle(&mut order);
        let (source, count) = match dice.below(8) {
            0 => (Place { first: 0, steps: [0; 3] }, 1),
            _ => placed(&mut dice, size, order),
        };
        let stored: Vec<u8> = (0..count).flat_map(|_| sample(&mut dice, from)).collect();
        let stored_at = |at: usize| &stored[at * from.size()..(at + 1) * from.size()];
        let no_data = (dice.below(2) == 0).then(|| match dice.below(4) {
            0 => -9999.1,
            _ => number(from, stored_at(source.first)),
        });
        let no_data = no_data.filter(|&code| can_have(from, code));
        let converter = Converter { from, to, no_data };

        let (target, count) = placed(&mut dice, size, [0, 1, 2]);
        let mut brick = vec![0xee; count * to.size()];
        prop_assert!(converter.copy(size, (&stored, source), (&mut brick, target)));
        let of_brick = |at: usize| &brick[at * to.size()..(at + 1) * to.size()];

        let (mut range, mut has_missing) = (None::<(f64, f64)>, false);
        let mut is_inside = vec![false; count];
        for (from, at) in places(size, source).zip(places(size, target)) {
            is_inside[at] = true;
            let found = found(to, of_brick(at));
            let Some(expected) = expected(&converter, stored_at(from)) else {
                has_missing = true;
                if to == VoxelType::F32 {
                    prop_assert!(found >= MISSING_THRESHOLD_F32.into(), "{} has no value", found);
                }
                continue;
            };
            prop_assert_eq!(found.to_bits(), expected.to_bits(), "{}, not {}", found, expected);
            range = Some(range.map_or((found, found), |(a, b)| (a.min(found), b.max(found))));
        }
        let untouched = (0..count).filter(|&at| !is_inside[at]);
        prop_assert!(untouched.flat_map(of_brick).all(|&byte| byte == 0xee));

        let no_data = no_data.filter(|_| to != VoxelType::F32).map(|code| to.no_data(code));
        let stats = measure(to, no_data, size, (&brick, target));
        prop_assert_eq!(stats, BrickStats { range, has_missing, absent: false, parts: 0 });

        // One sample less, on either side.
        let last = |place| places(size, place).max().unwrap();
        let short = &stored[..last(source) * from.size()];
        prop_assert!(!converter.copy(size, (short, source), (&mut brick, target)));
        let short = &mut brick[..last(target) * to.size()];
        prop_assert!(!converter.copy(size, (&stored, source), (short, target)));
    }
}

#[test]
fn half_floats_have_the_value_that_the_metadata_would_give_them() {
    for bits in 0..=u16::MAX {
        let (expected, found) = (f16_value(bits), half(bits));
        if expected.is_finite() {
            assert_eq!(found.to_bits(), num::narrow(expected).to_bits(), "{bits:#06x}");
        } else {
            assert!(found.is_nan(), "{bits:#06x}");
        }
    }
}

#[test]
fn bytes_are_turned_around_in_every_sample() {
    let turned = |data_type| {
        let mut bytes: Vec<u8> = (0..8).collect();
        swap_bytes(&mut bytes, data_type);
        bytes
    };
    assert_eq!(turned(DataType::U8), [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(turned(DataType::F16), [1, 0, 3, 2, 5, 4, 7, 6]);
    assert_eq!(turned(DataType::I32), [3, 2, 1, 0, 7, 6, 5, 4]);
    assert_eq!(turned(DataType::F64), [7, 6, 5, 4, 3, 2, 1, 0]);
}

/// Each of them alone, also in a brick at the edge of the data.
#[test]
fn an_eighth_that_varies_is_named() {
    let steps = [1, 8, 64];
    let named = |size, codes: &[(usize, u8)]| {
        let mut brick = vec![7; 512];
        for (at, code) in codes {
            brick[*at] = *code;
        }
        let place = Place { first: 0, steps };
        measure_eighths(VoxelType::U8, Some(9.0), (size, [4; 3]), (&brick, place))
    };
    for part in 0..8_usize {
        let at = |x, y, z| {
            let corner = [part & 1, part >> 1 & 1, part >> 2].map(|upper| upper * 4);
            corner[0] + x + (corner[1] + y) * steps[1] + (corner[2] + z) * steps[2]
        };
        let stats = named([8; 3], &[(at(3, 0, 3), 5)]);
        assert_eq!((stats.range, stats.parts), (Some((5.0, 7.0)), 1 << part));
        let stats = named([8; 3], &[(at(0, 3, 0), 9)]);
        assert!(stats.has_missing && stats.range == Some((7.0, 7.0)));
        assert_eq!(stats.parts, 1 << part, "a hole is a reason, too");
        // The data ends in the middle of the last eighth.
        assert_eq!(named([6, 6, 5], &[(at(1, 1, 0), 5)]).parts, 1 << part);
        assert_eq!(named([6, 6, 5], &[(at(2, 1, 0), 5)]).parts, u8::from(part & 1 == 0) << part);
    }
    assert_eq!(named([8, 3, 8], &[(0, 5)]).parts, 1, "nothing is in four of them");
    let upper: Vec<_> = (256..512).map(|at| (at, 5)).collect();
    let stats = named([8; 3], &upper);
    assert_eq!((stats.range, stats.parts), (Some((5.0, 7.0)), 0), "each has one value");
}
