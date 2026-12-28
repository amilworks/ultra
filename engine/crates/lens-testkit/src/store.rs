//! A data set as files: an OME-Zarr store, and the document that a server sends with it.

use std::{collections::BTreeMap, fs, path::Path};

use lens_core::{
    Axis, Level, Reduction, Semantics, VoxelType,
    glam::{DVec3, UVec3},
};
use lens_cpu::Samples as _;
use serde_json::{Value, json};

use crate::{Phantom, phantom::positions};

/// Where the store is, relative to the document.
const STORE: &str = "lens/store/phantom/";

/// Where level 0 is once more, in chunks for slices across x, y and z.
const ACROSS: [&str; 3] = ["across/x", "across/y", "across/z"];

impl Phantom {
    /// The metadata files of the store by their path in it.
    #[must_use]
    pub fn metadata(&self) -> BTreeMap<String, String> {
        let mut files = BTreeMap::new();
        let group = json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": { "ome": self.picture() },
        });
        files.insert("zarr.json".to_owned(), group.to_string());
        for (path, _, level) in self.arrays() {
            files.insert(format!("{path}/zarr.json"), self.array(&level).to_string());
        }
        files
    }

    /// The arrays of the store: their paths in it, the numbers of their levels, and their chunks.
    fn arrays(&self) -> Vec<(String, u32, Level)> {
        let base = self.info.levels.first().unwrap();
        let levels = (0..).zip(&self.info.levels).map(|(n, level)| (n.to_string(), n, *level));
        let cut = |(axis, path): (_, &str)| (path.to_owned(), 0, base.cut_across(Some(axis)));
        levels.chain(self.across().map(cut)).collect()
    }

    /// The axes across which slices have chunks of their own, and where these are.
    fn across(&self) -> impl Iterator<Item = (Axis, &'static str)> {
        let own = self.info.levels.first().unwrap().across;
        Axis::ALL.into_iter().zip(ACROSS).filter(move |(axis, _)| own[axis.index()].is_some())
    }

    /// The document of `docs/wire.md`. Its `ultra` block says what OME-Zarr has no place for,
    /// such as how the data lies in a patient. A folder written by [`save`](Self::save) does
    /// not have that.
    #[must_use]
    pub fn document(&self) -> String {
        let info = &self.info;
        let affine = info.space.index_to_world;
        let rows = [0, 1, 2].map(|row| {
            let [x, y, z] = affine.matrix3.row(row).to_array();
            [x, y, z, affine.translation[row]]
        });
        let channels = info.channels.iter().map(|channel| {
            json!({
                "name": channel.name,
                "color": channel.color,
                "active": channel.active,
                "window": channel.window.map(|window| [window.low, window.high]),
                "slope": channel.scale.slope(),
                "intercept": channel.scale.intercept(),
                "unit": channel.unit,
            })
        });
        let document = json!({
            "format": "ultra-lens",
            "version": 1,
            "store": STORE,
            "metadata": self.metadata(),
            "ultra": {
                "semantics": info.semantics,
                "space": {
                    "index_to_world": rows.concat(),
                    "unit": info.space.unit,
                    "frame": info.space.frame,
                },
                "channels": channels.collect::<Vec<_>>(),
                "no_data": info.no_data,
                "across": self.across().collect::<BTreeMap<_, _>>(),
            },
        });
        document.to_string()
    }

    /// The paths of all chunks.
    #[must_use]
    pub fn chunk_paths(&self) -> Vec<String> {
        let channels = self.info.channels.len();
        let mut paths = Vec::new();
        for (array, _, level) in self.arrays() {
            let chunks = level.chunks_touched(UVec3::ZERO, level.geometry.size);
            for (time, channel) in
                (0..self.info.times).flat_map(|time| (0..channels).map(move |c| (time, c)))
            {
                for UVec3 { x, y, z } in positions(chunks) {
                    paths.push(format!("{array}/c/{time}/{channel}/{z}/{y}/{x}"));
                }
            }
        }
        paths
    }

    /// The content of a chunk, or `None` if the store has none with this path.
    ///
    /// Zarr stores a chunk at the end of an axis in full size. What it has beyond the data is
    /// garbage here, so that a reader that uses it is found out.
    #[must_use]
    pub fn chunk(&self, path: &str) -> Option<Vec<u8>> {
        let (array, place) = path.split_once("/c/")?;
        let place: Vec<u32> = place.split('/').map(|n| n.parse().ok()).collect::<Option<_>>()?;
        let &[time, channel, z, y, x] = place.as_slice() else { return None };
        let (_, number, level) = self.arrays().into_iter().find(|(path, ..)| path == array)?;
        let (size, chunk) = (level.geometry.size, level.chunk_size());
        let chunks = level.chunks_touched(UVec3::ZERO, size);
        let coord = UVec3::new(x, y, z);
        let is_there = time < self.info.times
            && (channel as usize) < self.info.channels.len()
            && coord.cmplt(chunks).all();
        if !is_there {
            return None;
        }
        let mut bytes = Vec::new();
        for step in positions(chunk) {
            let index = coord * chunk + step;
            if index.cmplt(size).all() {
                self.write(self.code(number, time, channel, index), f32::NAN, &mut bytes);
            } else {
                bytes.extend(self.garbage());
            }
        }
        Some(bytes)
    }

    /// Writes the store into a folder.
    ///
    /// # Panics
    /// When something cannot be written.
    pub fn save(&self, folder: &Path) {
        let write = |path: &str, content: &[u8]| {
            let path = folder.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, content).unwrap();
        };
        for (path, text) in self.metadata() {
            write(&path, text.as_bytes());
        }
        for path in self.chunk_paths() {
            write(&path, &self.chunk(&path).unwrap());
        }
    }

    /// What the group says about the picture.
    fn picture(&self) -> Value {
        let info = &self.info;
        let spacing = info.space.spacing();
        // One number for every dimension. There are no steps along time and channels.
        let along = |other: f64, DVec3 { x, y, z }: DVec3| [other, other, z, y, x];
        let datasets = info.levels.iter().enumerate().map(|(number, level)| {
            let (scale, shift) = (level.geometry.scale, level.geometry.offset);
            json!({
                "path": number.to_string(),
                "coordinateTransformations": [
                    { "type": "scale", "scale": along(1.0, scale * spacing) },
                    { "type": "translation", "translation": along(0.0, shift * spacing) },
                ],
            })
        });
        let mut axes =
            vec![json!({ "name": "t", "type": "time" }), json!({ "name": "c", "type": "channel" })];
        for name in ["z", "y", "x"] {
            axes.push(match &info.space.unit {
                Some(unit) => json!({ "name": name, "type": "space", "unit": unit }),
                None => json!({ "name": name, "type": "space" }),
            });
        }
        let mut multiscale = json!({ "axes": axes, "datasets": datasets.collect::<Vec<_>>() });
        let kind = info.levels.get(1).and_then(|level| match level.reduction {
            Reduction::Mean => Some("mean"),
            Reduction::Sample => Some("nearest"),
            Reduction::Mode => Some("mode"),
            Reduction::Maximum => Some("max"),
            Reduction::None | Reduction::Unknown => None,
        });
        if let (Some(kind), Some(multiscale)) = (kind, multiscale.as_object_mut()) {
            multiscale.insert("type".to_owned(), kind.into());
        }
        match info.semantics {
            Semantics::Labels => {
                json!({ "version": "0.5", "image-label": {}, "multiscales": [multiscale] })
            }
            Semantics::Intensity | Semantics::Rgb => {
                json!({ "version": "0.5", "multiscales": [multiscale] })
            }
        }
    }

    /// The metadata of an array with the samples of a level in its chunks.
    fn array(&self, level: &Level) -> Value {
        let info = &self.info;
        let (size, chunk) = (level.geometry.size, level.chunk_size());
        json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [info.times as usize, info.channels.len(), size.z as usize, size.y as usize, size.x as usize],
            "data_type": match info.voxel {
                VoxelType::U8 => "uint8",
                VoxelType::U16 => "uint16",
                VoxelType::I16 => "int16",
                // The samples are the same bytes, but only a signed number can be below 0.
                VoxelType::U32 if info.no_data.is_some_and(|code| code < 0.0) => "int32",
                VoxelType::U32 => "uint32",
                VoxelType::F32 => "float32",
            },
            "chunk_grid": {
                "name": "regular",
                "configuration": { "chunk_shape": [1, 1, chunk.z, chunk.y, chunk.x] },
            },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": 0,
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["t", "c", "z", "y", "x"],
        })
    }
}
