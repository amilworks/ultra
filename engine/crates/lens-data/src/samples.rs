//! From the samples of a chunk to those of a brick, and what there is to say about them.
//!
//! These loops see every sample that is ever shown. They are written so that the compiler
//! can use SIMD, natively and in browsers: long rows, no way out in the middle, and
//! extremes in lanes that do not wait for each other. `benches/reader.rs` measures them.

use lens_core::{
    BrickStats, VoxelType, num,
    voxel::{MISSING_F32, MISSING_THRESHOLD_F32},
};

use crate::zarr::DataType;

/// Where the samples of a box are in a buffer. Positions and steps count samples. The axes
/// are in the brick's order of memory, the fastest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) first: usize,
    /// From one sample to the next along each axis. All zero if one sample stands for all.
    pub(crate) steps: [usize; 3],
}

/// Goes through a box that has a place in two buffers. Says how long the rows are, and where
/// each of them starts. Rows that follow each other in both buffers become a single one.
fn rows(
    mut size: [usize; 3],
    mut places: [Place; 2],
) -> (usize, impl Iterator<Item = [usize; 2]> + Clone) {
    for _ in 0..2 {
        let [nx, ny, nz] = size;
        if places.iter().all(|place| place.steps[1] == place.steps[0] * nx) {
            size = [nx * ny, nz, 1];
            for place in &mut places {
                let [dx, _, dz] = place.steps;
                place.steps = [dx, dz, 0];
            }
        }
    }
    let [length, ny, nz] = size;
    let start =
        move |y, z| places.map(|place| place.first + y * place.steps[1] + z * place.steps[2]);
    (length, (0..nz).flat_map(move |z| (0..ny).map(move |y| start(y, z))))
}

/// Turns the samples of a file, little-endian, into those of a brick.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Converter {
    pub(crate) from: DataType,
    pub(crate) to: VoxelType,
    /// The code that means "no data" in the file.
    pub(crate) no_data: Option<f64>,
}

impl Converter {
    /// Copies a box of samples. In the brick, its rows lie along the first axis of memory.
    ///
    /// Returns `false`, and may have copied a part, if the box leaves one of the buffers.
    #[must_use]
    pub(crate) fn copy(
        &self,
        size: [usize; 3],
        from: (&[u8], Place),
        to: (&mut [u8], Place),
    ) -> bool {
        macro_rules! run {
            ($type:ty, $convert:expr) => {{
                let convert = $convert;
                let convert = move |sample| convert(<$type>::from_le_bytes(sample));
                copy_rows(size, from, to, move |out, samples, step| {
                    convert_row(out, samples, step, convert)
                })
            }};
        }
        // A comparison with this is never true.
        let no_data = self.no_data.unwrap_or(f64::NAN);
        #[expect(clippy::float_cmp, reason = "a sample has this very code or another one")]
        let float = move |code: f64| {
            let has_value = code.abs() < f64::from(MISSING_THRESHOLD_F32) && code != no_data;
            if has_value { num::narrow(code) } else { MISSING_F32 }.to_le_bytes()
        };
        let missing = num::ceil_u32(self.to.no_data(no_data));
        // Another label that would get this number gets one with the same colour.
        let beside = if missing > 255 { missing - 255 } else { missing + 255 };
        #[expect(clippy::float_cmp, reason = "a sample has this very code or another one")]
        let label = move |label: u64, code: f64| {
            let short = short_label(label);
            let short = if short == missing { beside } else { short };
            if code == no_data { missing } else { short }.to_le_bytes()
        };
        let no_data = num::narrow(no_data);
        #[expect(clippy::float_cmp, reason = "a sample has this very code or another one")]
        let single = move |code: f32| {
            let has_value = code.abs() < MISSING_THRESHOLD_F32 && code != no_data;
            if has_value { code } else { MISSING_F32 }.to_le_bytes()
        };
        match (self.from, self.to) {
            (DataType::Bool, _) => run!(u8, |code: u8| [u8::from(code != 0)]),
            (DataType::U8, _) => copy_box::<1>(size, from, to),
            (DataType::I8, _) => run!(i8, |code: i8| i16::from(code).to_le_bytes()),
            (DataType::I16 | DataType::U16, _) => copy_box::<2>(size, from, to),
            (DataType::I32 | DataType::U32, VoxelType::U32) => copy_box::<4>(size, from, to),
            (DataType::I64 | DataType::U64, VoxelType::U32) if self.no_data.is_none() => {
                run!(u64, |label| short_label(label).to_le_bytes())
            }
            (DataType::I64, VoxelType::U32) => {
                run!(i64, |code: i64| label(code.cast_unsigned(), signed(code)))
            }
            (DataType::U64, VoxelType::U32) => run!(u64, |code| label(code, unsigned(code))),
            (DataType::F32, _) => run!(f32, single),
            (DataType::F16, _) => run!(u16, |bits| single(half(bits))),
            (DataType::F64, _) => run!(f64, float),
            (DataType::I32, _) => run!(i32, |code: i32| float(code.into())),
            (DataType::U32, _) => run!(u32, |code: u32| float(code.into())),
            (DataType::I64, _) => run!(i64, |code| float(signed(code))),
            (DataType::U64, _) => run!(u64, |code| float(unsigned(code))),
        }
    }
}

/// Copies a box row by row. `copy_row` gets the place of a row, all its samples up to the
/// last one, and the step from one to the next.
#[inline(always)]
#[expect(clippy::inline_always, reason = "every caller needs its own copy of the loops")]
fn copy_rows<const N: usize, const M: usize>(
    size: [usize; 3],
    (from, start): (&[u8], Place),
    (to, target): (&mut [u8], Place),
    copy_row: impl Fn(&mut [[u8; M]], &[[u8; N]], usize),
) -> bool {
    let (from, to) = (from.as_chunks().0, to.as_chunks_mut().0);
    let step = start.steps[0];
    let (length, rows) = rows(size, [start, target]);
    let Some(last) = length.checked_sub(1) else { return true };
    for [start, target] in rows {
        let samples = from.get(start..=start + last * step);
        let (Some(samples), Some(out)) = (samples, to.get_mut(target..=target + last)) else {
            return false;
        };
        copy_row(out, samples, step);
    }
    true
}

#[inline(always)]
#[expect(clippy::inline_always, reason = "every caller needs its own copy of the loops")]
fn convert_row<const N: usize, const M: usize>(
    out: &mut [[u8; M]],
    samples: &[[u8; N]],
    step: usize,
    convert: impl Fn([u8; N]) -> [u8; M],
) {
    match (step, samples) {
        (0, [sample, ..]) => out.fill(convert(*sample)),
        (1, _) => {
            for (out, sample) in out.iter_mut().zip(samples) {
                *out = convert(*sample);
            }
        }
        _ => {
            for (out, sample) in out.iter_mut().zip(samples.iter().step_by(step)) {
                *out = convert(*sample);
            }
        }
    }
}

/// Copies samples that a brick holds in the same form as the file.
fn copy_box<const N: usize>(
    size: [usize; 3],
    from: (&[u8], Place),
    to: (&mut [u8], Place),
) -> bool {
    copy_rows::<N, N>(size, from, to, |out, samples, step| match step {
        1 => out.copy_from_slice(samples),
        _ => convert_row(out, samples, step, |sample| sample),
    })
}

/// Whether a sample of this type can have a code. It cannot have 0.5 or -1 if it is a whole
/// number without a sign.
pub(crate) fn can_have(data_type: DataType, code: f64) -> bool {
    let (lowest, highest) = match data_type {
        DataType::Bool => (0.0, 1.0),
        DataType::I8 => (i8::MIN.into(), i8::MAX.into()),
        DataType::U8 => (0.0, u8::MAX.into()),
        DataType::I16 => (i16::MIN.into(), i16::MAX.into()),
        DataType::U16 => (0.0, u16::MAX.into()),
        DataType::I32 => (i32::MIN.into(), i32::MAX.into()),
        DataType::U32 => (0.0, u32::MAX.into()),
        DataType::I64 => (signed(i64::MIN), signed(i64::MAX)),
        DataType::U64 => (0.0, unsigned(u64::MAX)),
        DataType::F16 | DataType::F32 | DataType::F64 => return code.is_finite(),
    };
    code.fract() == 0.0 && (lowest..=highest).contains(&code)
}

/// Finds the smallest and the largest code in a box of a brick, and whether some of its
/// samples have no value. `no_data` is the code of these in the brick.
pub(crate) fn measure(
    voxel: VoxelType,
    no_data: Option<f64>,
    size: [usize; 3],
    (samples, place): (&[u8], Place),
) -> BrickStats {
    let (range, has_missing) = match voxel {
        VoxelType::U8 => measure_whole::<_, u8>(boxed(samples, size, place), no_data),
        VoxelType::U16 => measure_whole::<_, u16>(boxed(samples, size, place), no_data),
        VoxelType::I16 => measure_whole::<_, i16>(boxed(samples, size, place), no_data),
        VoxelType::U32 => measure_whole::<_, u32>(boxed(samples, size, place), no_data),
        VoxelType::F32 => measure_floats(boxed(samples, size, place)),
    };
    BrickStats { range, has_missing, absent: false, parts: 0 }
}

/// The same for a brick with `size` samples inside the data, and what there is to say about its
/// [eighths](BrickStats::parts). These are cut `half` way through the brick.
pub(crate) fn measure_eighths(
    voxel: VoxelType,
    no_data: Option<f64>,
    (size, half): ([usize; 3], [usize; 3]),
    (samples, place): (&[u8], Place),
) -> BrickStats {
    let mut brick = BrickStats { range: None, has_missing: false, absent: false, parts: 0 };
    for part in 0..8_u8 {
        let (mut inside, mut corner) = (size, place);
        for axis in 0..3 {
            let is_upper = part >> axis & 1 == 1;
            let [n, half] = [size[axis], half[axis]];
            inside[axis] = if is_upper { n.saturating_sub(half) } else { n.min(half) };
            corner.first += if is_upper { half * place.steps[axis] } else { 0 };
        }
        let stats = measure(voxel, no_data, inside, (samples, corner));
        let ranges = brick.range.into_iter().chain(stats.range);
        brick.range = ranges.reduce(|(low, high), (l, h)| (low.min(l), high.max(h)));
        brick.has_missing |= stats.has_missing;
        brick.parts |= u8::from(stats.is_stored()) << part;
    }
    brick
}

/// The rows of a box.
fn boxed<const N: usize>(
    samples: &[u8],
    size: [usize; 3],
    place: Place,
) -> impl Iterator<Item = &[[u8; N]]> + Clone {
    let samples = samples.as_chunks().0;
    let (length, starts) = rows(size, [place; 2]);
    starts.filter_map(move |[start, _]| samples.get(start..start + length))
}

fn measure_whole<'a, const N: usize, T: Number<N>>(
    mut rows: impl Iterator<Item = &'a [[u8; N]]> + Clone,
    no_data: Option<f64>,
) -> (Option<(f64, f64)>, bool) {
    let Some(missing) = no_data.and_then(T::exactly) else {
        return (extremes::<N, T>(rows, |_| true), false);
    };
    let range = extremes::<N, T>(rows.clone(), |code| code != missing);
    // To look at all of a row is faster than to stop at the first find.
    let is_in = |row: &[[u8; N]]| row.iter().fold(false, |a, &b| a | (T::read(b) == missing));
    (range, rows.any(is_in))
}

fn measure_floats<'a>(
    rows: impl Iterator<Item = &'a [[u8; 4]]> + Clone,
) -> (Option<(f64, f64)>, bool) {
    // What stands for "no data" is the largest number there is, so it shows in the range.
    match extremes::<4, f32>(rows.clone(), |_| true) {
        Some((_, high)) if high >= MISSING_THRESHOLD_F32.into() => {
            (extremes::<4, f32>(rows, |code| code < MISSING_THRESHOLD_F32), true)
        }
        range => (range, false),
    }
}

/// A number type of the bricks.
trait Number<const N: usize>: Copy + PartialOrd + Into<f64> {
    /// Every number lies between these.
    const LIMITS: (Self, Self);
    fn read(sample: [u8; N]) -> Self;
    /// The number with this code, if the type has it.
    fn exactly(code: f64) -> Option<Self>;
}

macro_rules! number {
    ($type:ty, $lowest:expr, $highest:expr, $near:expr) => {
        impl Number<{ size_of::<$type>() }> for $type {
            const LIMITS: (Self, Self) = ($lowest, $highest);
            #[inline]
            fn read(sample: [u8; size_of::<$type>()]) -> Self {
                Self::from_le_bytes(sample)
            }
            #[expect(clippy::float_cmp, reason = "it is this very code or another one")]
            fn exactly(code: f64) -> Option<Self> {
                let near: Option<Self> = $near(code);
                near.filter(|&near| f64::from(near) == code)
            }
        }
    };
}
number!(u8, u8::MIN, u8::MAX, |code| num::floor_i32(code).try_into().ok());
number!(u16, u16::MIN, u16::MAX, |code| num::floor_i32(code).try_into().ok());
number!(i16, i16::MIN, i16::MAX, |code| num::floor_i32(code).try_into().ok());
number!(u32, u32::MIN, u32::MAX, |code| Some(num::ceil_u32(code)));
number!(f32, f32::NEG_INFINITY, f32::INFINITY, |code| Some(num::narrow(code)));

/// Numbers that are compared at the same time. An eighth of a brick has as many in a row. With half
/// of them the loop takes several times as long, natively and in browsers.
const LANES: usize = 32;

/// The smallest and the largest number for which `counts` is true.
#[inline(always)]
#[expect(clippy::inline_always, reason = "every caller needs its own copy of the loops")]
fn extremes<'a, const N: usize, T: Number<N>>(
    rows: impl Iterator<Item = &'a [[u8; N]]>,
    counts: impl Fn(T) -> bool,
) -> Option<(f64, f64)> {
    let (lowest, highest) = T::LIMITS;
    let lower = |a: T, b: T| if b < a { b } else { a };
    let higher = |a: T, b: T| if b > a { b } else { a };
    let (mut lows, mut highs) = ([highest; LANES], [lowest; LANES]);
    let (mut low, mut high) = (highest, lowest);
    for row in rows {
        let (blocks, rest) = row.as_chunks::<LANES>();
        for block in blocks {
            for i in 0..LANES {
                let number = T::read(block[i]);
                let counts = counts(number);
                lows[i] = lower(lows[i], if counts { number } else { highest });
                highs[i] = higher(highs[i], if counts { number } else { lowest });
            }
        }
        for number in rest.iter().map(|&sample| T::read(sample)).filter(|&number| counts(number)) {
            (low, high) = (lower(low, number), higher(high, number));
        }
    }
    let low = lows.into_iter().fold(low, lower);
    let high = highs.into_iter().fold(high, higher);
    (low <= high).then(|| (low.into(), high.into()))
}

/// Turns the bytes of every sample around.
pub(crate) fn swap_bytes(samples: &mut [u8], data_type: DataType) {
    fn swap<const N: usize>(samples: &mut [u8]) {
        for sample in samples.as_chunks_mut::<N>().0 {
            sample.reverse();
        }
    }
    match data_type.size() {
        2 => swap::<2>(samples),
        4 => swap::<4>(samples),
        8 => swap::<8>(samples),
        _ => {}
    }
}

/// The value of a 16-bit float. What is not a finite number becomes NaN.
fn half(bits: u16) -> f32 {
    let bits = u32::from(bits);
    // The exponent and the fraction go to their places in a 32-bit float. That leaves the
    // number too small by a constant factor, 2^112, even where the exponent is 0.
    let size = f32::from_bits((bits & 0x7fff) << 13) * f32::from_bits(0x7780_0000);
    let sign = (bits & 0x8000) << 16;
    f32::from_bits(if size < 65_536.0 { size.to_bits() | sign } else { f32::NAN.to_bits() })
}

#[expect(clippy::cast_precision_loss, reason = "the source is marked as not exact")]
fn signed(code: i64) -> f64 {
    code as f64
}

#[expect(clippy::cast_precision_loss, reason = "the source is marked as not exact")]
fn unsigned(code: u64) -> f64 {
    code as f64
}

/// A 64-bit label in 32 bits. Labels below 2^32 stay as they are, and none becomes 0,
/// which means "nothing".
fn short_label(label: u64) -> u32 {
    let [a, b, c, d, e, f, g, h] = label.to_le_bytes();
    let short = u32::from_le_bytes([a, b, c, d]) ^ u32::from_le_bytes([e, f, g, h]);
    if short == 0 && label != 0 { 1 } else { short }
}

#[cfg(test)]
mod tests;
