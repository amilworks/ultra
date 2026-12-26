//! The threshold that divides a channel in two.

use super::{
    contrast::{Level, document, host},
    *,
};
use crate::Otsu;

fn otsu(host: &mut Host, time: u32) -> Option<Otsu> {
    host.reader.otsu(7, time, 0);
    host.finish();
    match host.finished.pop() {
        Some((7, Ok(Answer::Otsu(otsu)))) => otsu,
        other => panic!("{other:?}"),
    }
}

/// A volume in which every slice is brighter than the one before. So it matters which of them are
/// looked at.
fn volume([depth, height, width]: [u32; 3], value: impl Fn(u32) -> f64) -> Vec<f64> {
    let sample = |z: u32, y: u32, x: u32| {
        let pattern = (x * x + 3 * y * y + 7 * x * y) % 200;
        value(pattern + 11 * z + if (x + y).is_multiple_of(7) { 40 * (z % 3) } else { 0 })
    };
    let rows = (0..depth).flat_map(|z| (0..height).map(move |y| (z, y)));
    rows.flat_map(|(z, y)| (0..width).map(move |x| (z, y, x)))
        .map(|(z, y, x)| sample(z, y, x))
        .collect()
}

#[test]
fn a_volume_has_the_same_threshold_as_in_the_previous_viewer() {
    // What `profile_scalar_volume` of the Python worker says about the same volumes.
    let tenths = |n| f64::from(num::narrow(f64::from(n)) * 0.1_f32);
    let found = |data_type: &str, size: [u32; 3], chunk: [u64; 4], samples: Vec<f64>| {
        let [z, y, x] = size.map(u64::from);
        let level = Level { shape: [[1, z, y, x], chunk], samples };
        let found = otsu(&mut host(&[level], data_type, json!({})), 0).unwrap();
        assert!(found.is_usual);
        assert!(found.planes.is_sorted() && found.planes.last() == Some(&(size[0] - 1)));
        (found.code, found.samples, found.planes.len(), found.is_exact)
    };
    let size = [8, 60, 80];
    let samples = volume(size, |n| f64::from(9 * n));
    assert_eq!(found("uint16", size, [1, 2, 30, 40], samples), (1291.0, 38_400, 8, true));
    let size = [6, 480, 480];
    let samples = volume(size, |n| f64::from(n % 256));
    let expected = (127.0, 1 << 20, 6, false);
    assert_eq!(found("uint8", size, [1, 3, 240, 240], samples), expected, "too many samples");
    let size = [33, 16, 16];
    let samples = volume(size, |n| f64::from(9 * n));
    assert_eq!(found("uint16", size, [1, 1, 16, 16], samples), (2484.0, 8192, 32, false));
    let size = [50, 40, 40];
    let samples = volume(size, |n| f64::from(n) - 300.0);
    assert_eq!(found("int16", size, [1, 5, 20, 40], samples), (76.0, 51_200, 32, false));
    let size = [40, 32, 32];
    let expected = (f64::from(f32::from_bits(0x41fe_d734)), 32_768, 32, false);
    assert_eq!(found("float32", size, [1, 8, 32, 32], volume(size, tenths)), expected);
}

#[test]
fn a_threshold_belongs_to_one_time_point() {
    let mut samples = volume([2, 16, 16], f64::from);
    samples.extend(volume([2, 16, 16], |n| f64::from(1000 + 3 * n)));
    let level = Level { shape: [[2, 2, 16, 16], [1, 1, 16, 16]], samples };
    let mut host = host(&[level], "uint16", json!({}));
    let first = otsu(&mut host, 0).unwrap();
    assert!(host.fetches.iter().all(|fetch| fetch.path.starts_with("0/c/0/")));
    assert!(otsu(&mut host, 1).unwrap().code > first.code + 1000.0);
    // There is no third one.
    host.reader.otsu(7, 2, 0);
    host.finish();
    assert_eq!(host.finished, [(7, Err(ReadError::Outside))]);
}

#[test]
fn samples_without_a_value_do_not_count_for_a_threshold() {
    let shape = [[1, 1, 16, 32]; 2];
    let samples = |hole: f64| -> Vec<f64> {
        let value = |i: u32| if i % 32 < 16 { hole } else { 100.0 + f64::from(i % 3 * 50) };
        (0..512).map(value).collect()
    };
    let found = |data_type, hole, ultra| {
        let level = Level { shape, samples: samples(hole) };
        otsu(&mut host(&[level], data_type, ultra), 0).map(|otsu| (otsu.code, otsu.samples))
    };
    let expected = found("uint16", 65_535.0, json!({"no_data": 65_535})).unwrap();
    assert_eq!(expected.1, 256);
    assert!((100.0..200.0).contains(&expected.0), "{expected:?}");
    let floats = found("float32", f64::NAN, json!({})).unwrap();
    assert!(floats.1 == 256 && (100.0..200.0).contains(&floats.0), "{floats:?}");
    let level = Level { shape, samples: vec![9.0; 512] };
    assert_eq!(otsu(&mut host(&[level], "uint8", json!({"no_data": 9})), 0), None);
}

/// Averages lie between the two parts, and the threshold would move with them.
#[test]
fn a_large_file_is_judged_by_chunks_that_are_spread_evenly() {
    let size = [64, 64, 64];
    let samples = volume(size, |n| f64::from(9 * n));
    let finest = Level { shape: [[1, 64, 64, 64], [1, 4, 8, 8]], samples };
    let coarser = finest.averaged();
    let mut host = host(&[finest, coarser], "uint16", json!({}));
    let found = otsu(&mut host, 0).unwrap();
    // All slices of the usual ones together would be in 1,024 chunks.
    assert_eq!((found.samples, found.is_exact, found.is_usual), (64 * 64, false, false));
    let paths: Vec<_> = host.fetches.iter().map(|fetch| fetch.path.as_str()).collect();
    assert_eq!(paths.len(), 64);
    assert!(paths.iter().all(|path| path.starts_with("0/c/0/")), "{paths:?}");
    // In each chunk the slice in its middle, and in each eighth of the volume one of these.
    assert!(found.planes.iter().all(|z| z % 4 == 2), "{:?}", found.planes);
    for eighth in 0..8 {
        assert!(found.planes.iter().any(|z| z / 8 == eighth), "{:?}", found.planes);
    }
    assert!((2000.0..4500.0).contains(&found.code), "{}", found.code);
}

#[test]
fn there_is_no_threshold_where_one_chunk_is_too_large() {
    // All chunks are empty.
    let found = |shape, data_type| {
        let mut host = Host::open(&document(&[shape], data_type, json!({})), [].into(), LIMITS);
        otsu(&mut host, 0).map(|otsu| (otsu.samples, host.fetches.len()))
    };
    assert_eq!(found([[1, 1, 8192, 4096]; 2], "uint16"), Some((1 << 20, 1)), "64 MiB");
    assert_eq!(found([[1, 1, 8192, 4097]; 2], "uint16"), None, "more");
}

#[test]
fn labels_have_no_threshold() {
    let level = Level { shape: [[1, 1, 16, 16]; 2], samples: volume([1, 16, 16], f64::from) };
    let mut host = host(&[level], "uint16", json!({"semantics": "labels"}));
    assert_eq!(otsu(&mut host, 0), None);
    assert!(host.fetches.is_empty());
}
