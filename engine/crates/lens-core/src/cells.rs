//! The range of codes in small cubes of a brick.
//!
//! Most of a volume is empty, or behind something. Before a ray reads any samples it asks
//! for the range of the **cell** it is in and leaves the cell out if nothing in it can
//! change the pixel. The ranges are made once, where a brick is decoded, and hold for every
//! window, colour and mode.
//!
//! A cell has 8 samples along each axis. Interpolation between the last sample of a cell
//! and the first of the next one belongs to the cell before, so its range covers that next
//! sample too, as far as it lies in the same brick. Where two bricks meet, whoever reads
//! looks at the cells on both sides.

use glam::UVec3;

use crate::{BrickShape, VoxelType, num, voxel::MISSING_THRESHOLD_F32};

/// Samples along each edge of a cell.
pub const EDGE: u32 = 8;

/// `EDGE` as an index.
const STEP: usize = EDGE as usize;

/// Columns of samples that are looked at together. The compiler uses SIMD if it knows how
/// many there are.
const BLOCK: usize = 32;

/// Cells along each axis of a brick, in its order of memory. `None` for bricks that are
/// thinner than a cell: those are for slices.
#[must_use]
pub fn grid(brick: BrickShape) -> Option<UVec3> {
    let size = brick.stored_size();
    (size.min_element() >= EDGE).then(|| size / EDGE)
}

/// Bytes for the ranges of one brick.
#[must_use]
pub fn bytes(brick: BrickShape, voxel: VoxelType) -> u64 {
    grid(brick).map_or(0, |cells| num::volume(cells) * 2 * number(voxel) as u64)
}

/// Bytes of one end of a range. Labels only say whether there is any.
const fn number(voxel: VoxelType) -> usize {
    match voxel {
        VoxelType::U8 | VoxelType::U32 => 1,
        VoxelType::U16 | VoxelType::I16 => 2,
        VoxelType::F32 => 4,
    }
}

/// Measures the cells of a brick.
///
/// `inside` is the part of the brick, from its first corner, that lies in the data. Samples
/// outside it, those with the code `no_data`, and floats marked as missing do not count. For
/// every cell, x first, `out` receives the smallest and the largest code, little-endian in
/// the type of the samples. A cell without any value has a smallest code above its largest.
/// Labels are written as 255, or 0 for label 0, in one byte each.
///
/// Returns `false` and leaves `out` unfinished if one of the buffers is too short.
#[must_use]
pub fn measure(
    brick: BrickShape,
    voxel: VoxelType,
    inside: UVec3,
    no_data: Option<f64>,
    samples: &[u8],
    out: &mut [u8],
) -> bool {
    let Some(cells) = grid(brick) else {
        return out.is_empty();
    };
    let size = brick.stored_size();
    let part = Part {
        size: size.to_array().map(|n| n as usize),
        inside: inside.min(size).to_array().map(|n| n as usize),
        cells: cells.to_array().map(|n| n as usize),
    };
    if part.size[0].is_multiple_of(BLOCK) {
        part.measure::<BLOCK>(voxel, no_data, samples, out)
    } else {
        part.measure::<STEP>(voxel, no_data, samples, out)
    }
}

/// Reads the range of one cell. `None` outside the buffer, and when the cell has no value. The
/// shaders read them by themselves, so this is for tests.
#[must_use]
pub fn read(voxel: VoxelType, ranges: &[u8], cell: usize) -> Option<(f64, f64)> {
    let size = number(voxel);
    let start = cell.checked_mul(2 * size)?;
    let (low, high) = ranges.get(start..start.checked_add(2 * size)?)?.split_at(size);
    let value = |bytes: &[u8]| {
        Some(match voxel {
            VoxelType::U8 | VoxelType::U32 => f64::from(*bytes.first()?),
            VoxelType::U16 => f64::from(u16::from_le_bytes(bytes.try_into().ok()?)),
            VoxelType::I16 => f64::from(i16::from_le_bytes(bytes.try_into().ok()?)),
            VoxelType::F32 => f64::from(f32::from_le_bytes(bytes.try_into().ok()?)),
        })
    };
    let (low, high) = (value(low)?, value(high)?);
    (low <= high).then_some((low, high))
}

/// Sizes along the axes of memory.
struct Part {
    size: [usize; 3],
    inside: [usize; 3],
    cells: [usize; 3],
}

impl Part {
    fn measure<const BLOCK: usize>(
        &self,
        voxel: VoxelType,
        no_data: Option<f64>,
        samples: &[u8],
        out: &mut [u8],
    ) -> bool {
        macro_rules! scan {
            ($type:ty, $counts:expr, $encode:expr) => {
                self.scan::<BLOCK, { size_of::<$type>() }, _, $type>(
                    samples,
                    out,
                    (<$type>::MAX, <$type>::MIN),
                    <$type>::from_le_bytes,
                    $counts,
                    $encode,
                )
            };
        }
        // To compare samples is much faster than to compare codes.
        macro_rules! scan_whole {
            ($type:ty, $near:expr, $encode:expr) => {{
                let near: Option<$type> = no_data.and_then($near);
                match near.filter(|&near| no_data == Some(f64::from(near))) {
                    None => scan!($type, |_| true, $encode),
                    Some(missing) => scan!($type, |code| code != missing, $encode),
                }
            }};
        }
        match voxel {
            VoxelType::U8 => {
                scan_whole!(u8, |code| num::floor_i32(code).try_into().ok(), u8::to_le_bytes)
            }
            VoxelType::U16 => {
                scan_whole!(u16, |code| num::floor_i32(code).try_into().ok(), u16::to_le_bytes)
            }
            VoxelType::I16 => {
                scan_whole!(i16, |code| num::floor_i32(code).try_into().ok(), i16::to_le_bytes)
            }
            VoxelType::U32 => {
                let is_any = |label| [if label == 0 { 0 } else { 255 }];
                scan_whole!(u32, |code| Some(num::ceil_u32(code)), is_any)
            }
            VoxelType::F32 => {
                let near = no_data.map_or(f32::NAN, num::narrow);
                // Nothing is equal to NaN.
                let missing = if no_data == Some(near.into()) { near } else { f32::NAN };
                // Both are always compared: a branch would keep the compiler from using SIMD.
                #[expect(clippy::float_cmp, reason = "a sample has this very code or another one")]
                let counts = |code: f32| (code.abs() < MISSING_THRESHOLD_F32) & (code != missing);
                scan!(f32, counts, f32::to_le_bytes)
            }
        }
    }

    /// Goes through all rows that touch one row of cells and keeps the extremes of every
    /// column of samples, many columns at a time. Only then are the columns of each cell put
    /// together.
    fn scan<const BLOCK: usize, const N: usize, const M: usize, T: Copy + PartialOrd>(
        &self,
        samples: &[u8],
        out: &mut [u8],
        (highest, lowest): (T, T),
        decode: impl Fn([u8; N]) -> T,
        counts: impl Fn(T) -> bool,
        encode: impl Fn(T) -> [u8; M],
    ) -> bool {
        let [nx, ny, nz] = self.size;
        let [inside_x, inside_y, inside_z] = self.inside;
        let [cells_x, cells_y, cells_z] = self.cells;
        if samples.len() < nx * ny * nz * N || out.len() < cells_x * cells_y * cells_z * 2 * M {
            return false;
        }
        let smaller = |a: T, b: T| if b < a { b } else { a };
        let larger = |a: T, b: T| if b > a { b } else { a };
        let span = |cell: usize, end: usize| cell * STEP..(cell * STEP + STEP + 1).min(end);
        let samples = samples.as_chunks::<N>().0;
        let mut columns = vec![(highest, lowest); nx];
        let mut out = out.as_chunks_mut::<M>().0.iter_mut();
        for cell_z in 0..cells_z {
            for cell_y in 0..cells_y {
                for (block, columns) in columns.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
                    let (mut lows, mut highs) = ([highest; BLOCK], [lowest; BLOCK]);
                    for z in span(cell_z, inside_z) {
                        for y in span(cell_y, inside_y) {
                            let row = samples.get((z * ny + y) * nx + block * BLOCK..);
                            let row = row.and_then(|row| row.first_chunk::<BLOCK>());
                            let Some(row) = row else { return false };
                            for i in 0..BLOCK {
                                let value = decode(row[i]);
                                let counts = counts(value);
                                lows[i] = smaller(lows[i], if counts { value } else { highest });
                                highs[i] = larger(highs[i], if counts { value } else { lowest });
                            }
                        }
                    }
                    for (column, range) in columns.iter_mut().zip(lows.into_iter().zip(highs)) {
                        *column = range;
                    }
                }
                // Whole blocks reach over the edge of the data.
                columns.get_mut(inside_x..).unwrap_or_default().fill((highest, lowest));
                for cell_x in 0..cells_x {
                    let columns = columns.get(span(cell_x, nx)).unwrap_or_default();
                    let (low, high) = columns
                        .iter()
                        .fold((highest, lowest), |a, b| (smaller(a.0, b.0), larger(a.1, b.1)));
                    for value in [low, high] {
                        let Some(slot) = out.next() else { return false };
                        *slot = encode(value);
                    }
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// The definition, one cell after the other.
    fn plain(
        brick: BrickShape,
        inside: UVec3,
        value: impl Fn(UVec3) -> Option<f64>,
    ) -> Vec<Option<(f64, f64)>> {
        let mut ranges = Vec::new();
        let cells = grid(brick).unwrap();
        for z in 0..cells.z {
            for y in 0..cells.y {
                for x in 0..cells.x {
                    let first = UVec3::new(x, y, z) * EDGE;
                    let end = (first + EDGE + 1).min(inside);
                    let mut range = None;
                    for z in first.z..end.z {
                        for y in first.y..end.y {
                            for x in first.x..end.x {
                                let Some(v) = value(UVec3::new(x, y, z)) else {
                                    continue;
                                };
                                let (low, high) = range.unwrap_or((v, v));
                                range = Some((v.min(low), v.max(high)));
                            }
                        }
                    }
                    ranges.push(range);
                }
            }
        }
        ranges
    }

    fn index(size: UVec3, at: UVec3) -> usize {
        ((at.z * size.y + at.y) * size.x + at.x) as usize
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        #[test]
        fn ranges_are_those_of_the_definition(
            log2 in prop::array::uniform3(3_u8..7),
            inside in prop::array::uniform3(0_u32..70),
            seed: u64,
            voxel in prop_oneof![
                Just(VoxelType::U8), Just(VoxelType::U16), Just(VoxelType::I16),
                Just(VoxelType::U32), Just(VoxelType::F32),
            ],
            with_no_data: bool,
        ) {
            let brick = BrickShape::from_log2(log2[0], log2[1], log2[2]).unwrap();
            let size = brick.stored_size();
            let inside = UVec3::from(inside).min(size);
            let count = usize::try_from(brick.voxels()).unwrap();
            // Few different values, so that whole cells are missing or zero now and then.
            let mut state = seed | 1;
            let samples: Vec<u8> = (0..count)
                .flat_map(|_| {
                    state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
                    let v = u8::try_from(state >> 61).unwrap();
                    match voxel {
                        VoxelType::U8 => vec![v],
                        VoxelType::U16 => (u16::from(v) * 300).to_le_bytes().to_vec(),
                        VoxelType::I16 => (i16::from(v) * 300 - 900).to_le_bytes().to_vec(),
                        VoxelType::U32 => u32::from(v / 4).to_le_bytes().to_vec(),
                        VoxelType::F32 if v == 5 => crate::voxel::MISSING_F32.to_le_bytes().to_vec(),
                        VoxelType::F32 if v == 6 => f32::MIN.to_le_bytes().to_vec(),
                        VoxelType::F32 => (f32::from(v) - 3.5).to_le_bytes().to_vec(),
                    }
                })
                .collect();
            let no_data = with_no_data.then(|| voxel.read(&samples, 0)).flatten();
            let expected = plain(brick, inside, |at| {
                voxel
                    .read(&samples, index(size, at))
                    .filter(|&v| Some(v) != no_data)
                    .map(|v| if voxel == VoxelType::U32 { 255.0 * v.min(1.0) } else { v })
            });
            let mut out = vec![0x33; usize::try_from(bytes(brick, voxel)).unwrap()];
            prop_assert!(measure(brick, voxel, inside, no_data, &samples, &mut out));
            for (cell, expected) in expected.into_iter().enumerate() {
                prop_assert_eq!(read(voxel, &out, cell), expected, "cell {}", cell);
            }
        }
    }

    #[test]
    fn slices_have_no_cells() {
        for axis in crate::Axis::ALL {
            let brick = BrickShape::planar(axis);
            assert_eq!(grid(brick), None);
            assert_eq!(bytes(brick, VoxelType::U16), 0);
            assert!(measure(brick, VoxelType::U16, UVec3::ONE, None, &[], &mut []));
        }
        assert_eq!(bytes(BrickShape::CUBE, VoxelType::U16), 512 * 4);
        assert_eq!(bytes(BrickShape::from_log2(5, 5, 5).unwrap(), VoxelType::F32), 64 * 8);
    }

    #[test]
    fn short_buffers_are_refused() {
        let brick = BrickShape::from_log2(5, 5, 5).unwrap();
        let (samples, mut out) = (vec![0; 32_768], vec![0; 128]);
        let all = UVec3::splat(32);
        assert!(measure(brick, VoxelType::U8, all, None, &samples, &mut out));
        assert!(!measure(brick, VoxelType::U8, all, None, &samples[1..], &mut out));
        assert!(!measure(brick, VoxelType::U8, all, None, &samples, &mut out[1..]));
        assert_eq!(read(VoxelType::U8, &out, 64), None);
    }
}
