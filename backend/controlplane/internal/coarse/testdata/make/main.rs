//! Prints the cases that the tests of the Go package `coarse` read, with the results that
//! `lens_core` has for them. Run it in `engine/`:
//!
//! ```sh
//! testdata=../backend/controlplane/internal/coarse/testdata
//! cargo run --target-dir target --manifest-path $testdata/make/Cargo.toml > $testdata/cases.json
//! ```

use lens_core::{LevelGeometry, VoxelType, glam::UVec3, pyramid};
use serde_json::{Value, json};

const ABOUT: &str = "Made by make/main.rs from lens_core::pyramid. Samples lie row by row and \
    plane by plane. null is a sample without a value: the code no_data, or NaN if there is none.";

/// The size and spacing of a file along x, y, z, and the longest axis of its last level.
const FILES: [([u32; 3], [f64; 3], u32); 14] = [
    ([500, 300, 200], [1.0, 1.0, 1.0], 64),
    ([512, 512, 600], [0.7, 0.7, 1.0], 128),
    ([512, 512, 60], [0.7, 0.7, 5.0], 32),
    ([24, 256, 256], [5.0, 0.9, 0.9], 32),
    ([2048, 2048, 300], [0.4, 0.4, 2.0], 128),
    ([200, 100, 100], [0.3, 0.45, 0.2], 10),
    // The planes are just near enough to be halved with the others, and just not.
    ([64, 64, 64], [1.0, 1.0, 1.5], 8),
    ([64, 64, 64], [1.0, 1.0, 1.500_000_000_000_000_2], 8),
    ([1000, 600, 1], [4.0, 4.0, 1.0], 256),
    ([100_000, 80_001, 1], [0.25, 0.25, 1.0], 128),
    ([1, 1, 5000], [1.0, 1.0, 1.0], 1000),
    ([129, 128, 127], [1.0, 1.0, 1.0], 128),
    ([128, 128, 128], [1.0, 1.0, 1.0], 128),
    ([3, 2, 1], [1.0, 1.0, 1.0], 0),
];

/// The size of a picture, and how many samples of it become one.
type Shape = ([u32; 3], [u32; 3]);

const SHAPES: [Shape; 7] = [
    ([5, 3, 2], [2, 2, 2]),
    ([18, 2, 1], [2, 2, 1]),
    ([9, 5, 1], [4, 4, 1]),
    ([17, 1, 2], [8, 8, 8]),
    ([4, 3, 3], [1, 2, 2]),
    ([7, 2, 2], [3, 1, 2]),
    ([5, 2, 3], [16, 2, 2]),
];

const TYPES: [&str; 10] = [
    "uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64", "float32", "float64",
];

fn main() {
    let mut dice = Dice(1);
    let mut shapes = SHAPES.into_iter().cycle();
    let mut averages = Vec::new();
    for name in TYPES {
        for no_data in [None, Some(if name.starts_with("uint") { 77.0 } else { -99.0 })] {
            let shape = shapes.next().expect("the shapes are repeated");
            let is_float = name.starts_with("float");
            let sample = || {
                // If samples can be missing at all, every second one is.
                let known = !is_float && no_data.is_none() || dice.below(2) == 0;
                known.then(|| dice.sample(name)).filter(|&value| Some(value) != no_data)
            };
            averages.push(case(name, no_data, shape, average(is_float), sample));
        }
    }
    let mut labels = Vec::new();
    for (shape, name) in SHAPES.into_iter().zip(["uint8", "uint16", "uint32"].into_iter().cycle()) {
        labels.push(case(name, None, shape, most_frequent, || Some(dice.below(4) as f64)));
    }
    println!("{{\n\"about\": {},", json!(ABOUT));
    println!("\"factors\": [\n{}\n],", FILES.map(factors).join(",\n"));
    println!("\"averages\": [\n{}\n],", averages.join(",\n"));
    println!("\"labels\": [\n{}\n]\n}}", labels.join(",\n"));
}

fn factors((size, spacing, largest): ([u32; 3], [f64; 3], u32)) -> String {
    let factors = pyramid::factors(size.into(), spacing.into(), largest);
    let factors: Vec<_> = factors.iter().map(UVec3::to_array).collect();
    let (size, spacing, factors) = (json!(size), json!(spacing), json!(factors));
    format!(r#"{{"size":{size},"spacing":{spacing},"largest":{largest},"factors":{factors}}}"#)
}

/// A picture, whose samples `sample` makes, and its coarser level by a rule.
fn case(
    name: &str,
    no_data: Option<f64>,
    (size, factor): Shape,
    rule: impl Fn(&[Option<f64>]) -> Option<f64>,
    mut sample: impl FnMut() -> Option<f64>,
) -> String {
    let (size, factor) = (UVec3::from(size), UVec3::from(factor));
    let base: Vec<_> = positions(size).map(|_| sample()).collect();
    let level = LevelGeometry::averaged(size, factor).size;
    let reduced = positions(level).map(|index| {
        let first = index * factor;
        let block: Vec<_> = positions(factor.min(size - first))
            .map(|step| first + step)
            .map(|at| base[((at.z * size.y + at.y) * size.x + at.x) as usize])
            .collect();
        rule(&block)
    });
    let reduced: Vec<_> = reduced.map(|value| stored(name, value)).collect();
    let base: Vec<_> = base.iter().map(|&value| stored(name, value)).collect();
    let (size, factor) = (json!(size.to_array()), json!(factor.to_array()));
    let (no_data, base, reduced) = (json!(no_data), json!(base), json!(reduced));
    format!(
        r#"{{"type":"{name}","no_data":{no_data},"size":{size},"factor":{factor},"base":{base},"reduced":{reduced}}}"#
    )
}

/// All positions, x fastest and z slowest.
fn positions(size: UVec3) -> impl Iterator<Item = UVec3> {
    let row = move |y, z| (0..size.x).map(move |x| UVec3::new(x, y, z));
    (0..size.z).flat_map(move |z| (0..size.y).flat_map(move |y| row(y, z)))
}

fn average(is_float: bool) -> impl Fn(&[Option<f64>]) -> Option<f64> {
    // Only that matters of a type.
    let voxel = if is_float { VoxelType::F32 } else { VoxelType::I16 };
    move |block| pyramid::average(voxel, block.iter().copied())
}

fn most_frequent(block: &[Option<f64>]) -> Option<f64> {
    let labels = block.iter().flatten().map(|&label| label as u32);
    Some(f64::from(pyramid::most_frequent(labels)))
}

/// A number as the type stores it, with as few digits as say it exactly.
fn stored(name: &str, value: Option<f64>) -> Value {
    let Some(value) = value else { return Value::Null };
    match name {
        "float32" => json!((value as f32).to_string().parse::<f64>().ok()),
        "float64" => json!(value),
        _ if value < 0.0 => json!(value as i64),
        _ => json!(value as u64),
    }
}

/// Random numbers, the same each time.
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> u64 {
        // Splitmix64.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mixed = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    /// A sample from the whole range of the type, if it is one of whole numbers. Those of 64 bits
    /// are such that f64 has them exactly.
    fn sample(&mut self, name: &str) -> f64 {
        let bits = self.next();
        match name {
            "uint8" => f64::from(bits as u8),
            "int8" => f64::from(bits as i8),
            "uint16" => f64::from(bits as u16),
            "int16" => f64::from(bits as i16),
            "uint32" => f64::from(bits as u32),
            "int32" => f64::from(bits as i32),
            "uint64" => (bits >> 12 << 12) as f64,
            "int64" => (bits as i64 >> 12 << 12) as f64,
            "float32" => f64::from(self.float() as f32),
            _ => self.float(),
        }
    }

    /// The sizes are very different, so that the order of a sum decides its last digits.
    fn float(&mut self) -> f64 {
        let size = [1e-3, 1.0, 1e6, 1e12][self.below(4) as usize];
        (self.below(2000) as f64 - 999.5) * size
    }
}
