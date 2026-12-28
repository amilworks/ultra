//! The document that describes a file. `docs/wire.md` defines it.

use std::collections::BTreeMap;

use lens_core::{Semantics, SpaceFrame, color::Rgb};
use serde::{Deserialize, Serialize, de::IgnoredAny};

/// Where a file's data is and what it means.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Document {
    /// Always [`Document::FORMAT`].
    pub format: String,
    /// At most [`Document::VERSION`].
    pub version: u32,
    /// Where the store is, relative to the document.
    pub store: String,
    /// The picture's group inside the store, without slashes at the ends.
    #[serde(default)]
    pub image: String,
    /// The text of every Zarr metadata file by its path in the store.
    pub metadata: BTreeMap<String, String>,
    /// What the server knows beyond the store's own metadata.
    #[serde(default)]
    pub ultra: Facts,
}

impl Document {
    /// The value of `format`.
    pub const FORMAT: &str = "ultra-lens";
    /// The newest version this reader understands.
    pub const VERSION: u32 = 1;
}

/// Facts that win over the store's own metadata.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Facts {
    /// A name to show.
    pub name: Option<String>,
    /// What the numbers mean.
    pub semantics: Option<Semantics>,
    /// Physical space.
    pub space: Option<SpaceFacts>,
    /// One entry for every channel.
    pub channels: Option<Vec<ChannelFacts>>,
    /// The time axis.
    pub time: Option<TimeFacts>,
    /// A stored code that means "no data".
    pub no_data: Option<f64>,
    /// The first level that is not stored. The server computes it, and all after it, from level 0.
    pub computed_from: Option<u32>,
    /// Where level 0 is there again for slices across x and y.
    pub across: AcrossFacts,
    /// The pictures of a store that holds several.
    pub images: Vec<ImageRef>,
    /// Is there if the chunks are not in the store, because they have to be made from a video. What is in
    /// it matters only to whoever makes them.
    #[serde(skip_serializing)]
    pub video: Option<IgnoredAny>,
    /// Facts the interface discloses.
    pub notes: Vec<String>,
    /// Is there while the server still unpacks the file.
    pub preparing: Option<Preparing>,
}

/// Arrays with the samples of level 0 in chunks that are flat along one axis. Their paths are
/// relative to the group of the picture.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AcrossFacts {
    /// Flat along x.
    pub x: Option<String>,
    /// Flat along y.
    pub y: Option<String>,
}

/// How far the server is with a file that it unpacks.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Preparing {
    /// How much of it is done, from 0 to 1.
    pub progress: f64,
    /// So many time points can be read, from the first one on. The server makes everybody wait who
    /// asks for another.
    pub times: u32,
}

/// Physical space.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpaceFacts {
    /// Three rows of four numbers, row by row.
    pub index_to_world: [f64; 12],
    /// The unit of world coordinates.
    #[serde(default)]
    pub unit: Option<String>,
    /// Which way the world axes point.
    #[serde(default)]
    pub frame: SpaceFrame,
}

/// One channel.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ChannelFacts {
    /// Its name.
    pub name: Option<String>,
    /// Its colour.
    pub color: Option<Rgb>,
    /// Whether 0 is white, as in some scans.
    pub inverted: Option<bool>,
    /// Whether it is shown at first.
    pub active: Option<bool>,
    /// The first display window, in physical units.
    pub window: Option<[f64; 2]>,
    /// `physical = slope · code + intercept`.
    pub slope: Option<f64>,
    /// See `slope`.
    pub intercept: Option<f64>,
    /// The unit of physical values.
    pub unit: Option<String>,
}

/// The time axis.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimeFacts {
    /// Time between points.
    pub step: f64,
    /// Its unit.
    #[serde(default)]
    pub unit: Option<String>,
    /// When each point begins, if the steps are not all alike.
    #[serde(default)]
    pub at: Option<Vec<f64>>,
}

/// One of several pictures in a store.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageRef {
    /// To be asked for with `?image=`.
    pub path: String,
    /// A name to show.
    #[serde(default)]
    pub name: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    /// The number 1 is another value than 1.0 for `serde_json`.
    fn with_floats(value: Value) -> Value {
        match value {
            Value::Number(number) => json!(number.as_f64()),
            Value::Array(values) => values.into_iter().map(with_floats).collect(),
            Value::Object(fields) => {
                fields.into_iter().map(|(name, value)| (name, with_floats(value))).collect()
            }
            other => other,
        }
    }

    /// A fact with another name than the server's would be missing, and nobody would hear of it.
    #[test]
    fn every_fact_in_the_example_of_the_contract_has_the_same_name_here() {
        let (_, example) = include_str!("../../../docs/wire.md").split_once("```jsonc").unwrap();
        let lines = example.split_once("```").unwrap().0.lines();
        let text: String = lines.filter(|line| !line.trim_start().starts_with("//")).collect();
        let document: Document = serde_json::from_str(&text).unwrap();
        let understood = serde_json::to_value(document).unwrap();
        let expected = serde_json::from_str(&text).unwrap();
        assert_eq!(with_floats(understood), with_floats(expected));
    }
}
