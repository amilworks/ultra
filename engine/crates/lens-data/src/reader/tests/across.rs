//! Level 0 a second and a third time, in chunks for slices across x and y.

use super::{
    contrast::{Level, host, look, sight},
    *,
};
use crate::Extent;

/// Samples along t, z, y and x.
const SIZE: [u64; 4] = [2, 16, 64, 96];

/// Each of them says where it is.
fn code(at: [u64; 4]) -> f64 {
    num::count(at.iter().zip(SIZE).fold(0, |place, (i, size)| place * size + i) % 65_521)
}

/// A stack in which each image is a chunk. The arrays 1 and 2 have the same samples in chunks that
/// are flat across x and y.
fn stack(ultra: serde_json::Value) -> Host {
    let samples: Vec<f64> = positions(&SIZE).map(|at| code([at[0], at[1], at[2], at[3]])).collect();
    let chunks = [[1, 1, 64, 96], [1, 16, 32, 8], [1, 16, 8, 32]];
    let arrays = chunks.map(|chunk| Level { shape: [SIZE, chunk], samples: samples.clone() });
    host(&arrays, "uint16", ultra)
}

fn with_all() -> Host {
    stack(json!({"across": {"x": "1", "y": "2"}}))
}

/// The arrays from which something was fetched since the last time.
fn arrays(host: &mut Host) -> BTreeSet<String> {
    host.fetches.drain(..).map(|fetch| fetch.path[..1].to_owned()).collect()
}

fn only(array: &str) -> BTreeSet<String> {
    BTreeSet::from([array.to_owned()])
}

#[test]
fn slices_have_the_samples_of_level_0_whatever_chunks_they_are_cut_from() {
    let mut host = with_all();
    let info = host.reader.info().clone();
    for (brick, coord, array) in [
        (BrickShape::planar(Axis::X), [5, 0, 0], "1"),
        (BrickShape::planar(Axis::Y), [0, 7, 0], "2"),
        (BrickShape::planar(Axis::Z), [0, 0, 1], "0"),
        (BrickShape::CUBE, [1, 0, 0], "0"),
    ] {
        let mut bricks = UVec3::ONE;
        if let Some(axis) = brick.normal() {
            bricks[axis.index()] = 8;
        }
        let shape = BlockShape { bricks, channels: 1, times: 1 };
        let key = BlockKey { time: 1, channel: 0, level: 0, coord };
        let block = host.read(BlockRequest { brick, shape, key }).unwrap();
        assert_eq!(arrays(&mut host), only(array), "{brick:?}");

        let stored = brick.stored_size();
        let mut seen = 0;
        let bytes = usize::try_from(brick.bytes(info.voxel)).unwrap();
        for ((key, _), data) in block.bricks.iter().zip(block.data.chunks_exact(bytes)) {
            let steps = positions(&[stored.z, stored.y, stored.x].map(u64::from));
            for (step, sample) in steps.zip(data.as_chunks::<2>().0) {
                let mut at = UVec3::from(key.coord) * brick.size();
                for (axis, step) in brick.order().into_iter().zip(step.iter().rev()) {
                    at[axis.index()] += u32::try_from(*step).unwrap();
                }
                if at.cmplt(info.size()).all() {
                    let expected = code([1, at.z, at.y, at.x].map(u64::from));
                    assert_eq!(f64::from(u16::from_le_bytes(*sample)), expected, "{at}");
                    seen += 1;
                }
            }
        }
        // Eight slices, or the rest of the picture behind the first cube.
        let across = brick.normal().map_or(32 * 64 * 16, |axis| {
            8 * num::volume(info.size()) / u64::from(info.size()[axis.index()])
        });
        assert_eq!(seen, across, "{brick:?}");
    }
}

/// The pointer meets another image with every step down a slice across y.
#[test]
fn a_value_comes_from_the_chunks_of_the_slice_that_somebody_looks_at() {
    for (across, array) in [(Axis::X, "1"), (Axis::Y, "2"), (Axis::Z, "0")] {
        let mut host = with_all();
        host.reader.probe(4, 1, uvec3(70, 41, 9), Some(across), &[0]);
        host.finish();
        let Some((4, Ok(Answer::Values(values)))) = host.finished.pop() else { panic!() };
        assert_eq!(values[0].physical, Some(code([1, 9, 41, 70])));
        assert_eq!(arrays(&mut host), only(array), "across {across:?}");
    }
}

#[test]
fn what_is_in_sight_is_looked_at_where_the_least_has_to_be_read_for_it() {
    let mut host = with_all();
    for (ends, array) in [
        ([[40, 0, 0], [41, 64, 16]], "1"),
        ([[0, 20, 0], [96, 22, 16]], "2"),
        ([[0, 0, 3], [96, 64, 4]], "0"),
        // One chunk of either kind has it, and an image is larger.
        ([[0, 0, 3], [16, 8, 4]], "2"),
    ] {
        assert!(look(&mut host, sight(1, 0, ends)).is_some());
        assert_eq!(arrays(&mut host), only(array), "{ends:?}");
    }
    // The window of the whole channel is that of a file without these chunks.
    let whole = look(&mut host, Extent::Full);
    assert_eq!(arrays(&mut host), only("0"));
    assert_eq!(whole, look(&mut stack(json!({})), Extent::Full));
}
