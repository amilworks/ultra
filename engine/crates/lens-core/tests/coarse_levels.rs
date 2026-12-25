//! The control plane makes coarser levels too, in Go. Both have to give the same numbers.

use lens_core::{LevelGeometry, VoxelType, glam::UVec3, num, pyramid};
use serde::Deserialize;

const CASES: &str =
    include_str!("../../../../backend/controlplane/internal/coarse/testdata/cases.json");

#[derive(Deserialize)]
struct Cases {
    factors: Vec<Factors>,
    averages: Vec<Picture>,
    labels: Vec<Picture>,
}

#[derive(Deserialize)]
struct Factors {
    size: [u32; 3],
    spacing: [f64; 3],
    largest: u32,
    factors: Vec<[u32; 3]>,
}

#[derive(Deserialize)]
struct Picture {
    #[serde(rename = "type")]
    number: String,
    size: [u32; 3],
    factor: [u32; 3],
    /// `None` is a sample without a value.
    base: Vec<Option<f64>>,
    reduced: Vec<Option<f64>>,
}

impl Picture {
    /// The samples that each coarser sample covers.
    fn blocks(&self) -> Vec<Vec<Option<f64>>> {
        let (size, factor) = (UVec3::from(self.size), UVec3::from(self.factor));
        let level = LevelGeometry::averaged(size, factor).size;
        let mut blocks = vec![Vec::new(); level.element_product() as usize];
        for (at, &sample) in (0..).zip(&self.base) {
            let block =
                UVec3::new(at % size.x, at / size.x % size.y, at / size.x / size.y) / factor;
            blocks[((block.z * level.y + block.y) * level.x + block.x) as usize].push(sample);
        }
        blocks
    }
}

#[test]
fn the_control_plane_makes_the_same_levels() {
    let cases: Cases = serde_json::from_str(CASES).expect("the cases are JSON");
    assert!(!cases.factors.is_empty() && !cases.averages.is_empty() && !cases.labels.is_empty());
    for case in cases.factors {
        let factors = pyramid::factors(case.size.into(), case.spacing.into(), case.largest);
        assert_eq!(factors, case.factors.into_iter().map(UVec3::from).collect::<Vec<_>>());
    }
    for case in cases.averages {
        let is_float = case.number.starts_with("float");
        let voxel = if is_float { VoxelType::F32 } else { VoxelType::I16 };
        let narrow = case.number == "float32";
        let stored = |value: f64| if narrow { f64::from(num::narrow(value)) } else { value };
        for (block, expected) in case.blocks().into_iter().zip(&case.reduced) {
            let block = block.into_iter().map(|sample| sample.map(stored));
            let average = pyramid::average(voxel, block);
            assert_eq!(average.map(stored), expected.map(stored), "{}", case.number);
        }
    }
    for case in cases.labels {
        for (block, expected) in case.blocks().into_iter().zip(&case.reduced) {
            let label = pyramid::most_frequent(block.iter().flatten().map(|&label| label as u32));
            assert_eq!(Some(f64::from(label)), *expected);
        }
    }
}
