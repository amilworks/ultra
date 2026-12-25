//! Collects the metadata of a picture into the document that the server sends to a browser.
//!
//! `docs/wire.md` says what belongs into it. The rules and limits here are those of the server
//! (`lens_zarr.go`), so that both open the same files.

use std::collections::BTreeMap;

use anyhow::{Context as _, Result, ensure};
use lens_core::{SourceInfo, num};
use lens_data::{
    Dataset, Document,
    document::{Facts, ImageRef},
    json::parse,
};
use serde_json::Value;

use crate::folder::Folder;

/// The largest metadata file.
const FILE_BYTES: u64 = 1 << 20;
/// The most text in a document.
const DOCUMENT_BYTES: usize = 4 << 20;
/// How large the smallest level may be, for one channel and one time point. It is what a
/// browser reads first.
const COARSEST_BYTES: u64 = 512 << 20;
/// How many pictures of a store are opened to learn their name.
const NAMED_IMAGES: usize = 100;

/// Opens a picture of a store. "" is the store itself, or the first of several pictures in it.
pub(crate) fn open(folder: &Folder, image: &str) -> Result<Dataset> {
    let dataset = Dataset::open(&describe(folder, image)?)?;
    // The name of a type ends with its bits. Only `bool` has none.
    let bits = dataset.data_type().trim_start_matches(|c: char| !c.is_ascii_digit());
    let sample_bytes = bits.parse().map_or(1, |bits: u64| bits / 8);
    let levels = dataset.info().levels.iter();
    let coarsest = levels.map(|level| num::volume(level.geometry.size)).min().unwrap_or(0);
    ensure!(
        coarsest.saturating_mul(sample_bytes) <= COARSEST_BYTES,
        "even its smallest level has more than {} MiB for one channel and time point",
        COARSEST_BYTES >> 20
    );
    Ok(dataset)
}

fn describe(folder: &Folder, image: &str) -> Result<Document> {
    let root = Group::read(folder, "")?;
    let is_picture = root.as_ref().is_some_and(|root| !root.levels().is_empty());
    let images = if is_picture { Vec::new() } else { images(folder)? };
    let picture = match images.first() {
        _ if !image.is_empty() => Group::read(folder, &inside(image)?)?,
        Some(first) => Group::read(folder, &first.path)?,
        None => root,
    };
    let picture = picture.filter(|picture| !picture.levels().is_empty());
    let picture = picture.with_context(|| match image {
        "" => "there is no OME-Zarr picture in it".to_owned(),
        _ => format!("there is no OME-Zarr picture at {image:?} in it"),
    })?;

    let mut notes = Vec::new();
    let mut levels = picture.levels();
    if levels.len() > SourceInfo::MAX_LEVELS {
        levels.truncate(SourceInfo::MAX_LEVELS);
        notes.push(format!("level:ignored:{}", SourceInfo::MAX_LEVELS));
    }
    let mut metadata = picture.files;
    for level in levels {
        let path = join(&picture.path, &inside(&level)?);
        let file = join(&path, if picture.is_v3 { "zarr.json" } else { ".zarray" });
        // The reader knows which level may be missing.
        let Some(text) = read(folder, &file)? else { continue };
        let array = parse(&text).with_context(|| format!("{file} is no JSON"))?;
        if !picture.is_v3 {
            check_separator(folder, &path, &array).with_context(|| file.clone())?;
        }
        metadata.insert(file, text);
        ensure!(
            metadata.values().map(String::len).sum::<usize>() <= DOCUMENT_BYTES,
            "its metadata has more than {} MiB",
            DOCUMENT_BYTES >> 20
        );
    }
    Ok(Document {
        format: Document::FORMAT.to_owned(),
        version: Document::VERSION,
        store: String::new(),
        image: picture.path,
        metadata,
        ultra: Facts { images, notes, ..Facts::default() },
    })
}

/// The pictures of a store that is none itself: those that bioformats2raw lists, or else the
/// groups 0, 1, 2 and so on.
fn images(folder: &Folder) -> Result<Vec<ImageRef>> {
    let mut paths = Vec::new();
    if let Some(collection) = Group::read(folder, "OME")? {
        for path in collection.ome["series"].as_array().into_iter().flatten() {
            paths.push(inside(path.as_str().unwrap_or_default().trim())?);
        }
    }
    if paths.is_empty() {
        let numbers = (0..).map(|number: u32| number.to_string());
        paths = numbers.take_while(|path| folder.has_folder(path)).collect();
    }
    let mut images = Vec::new();
    for (number, path) in paths.into_iter().enumerate() {
        let mut name = None;
        if number < NAMED_IMAGES {
            match Group::read(folder, &path) {
                Ok(Some(group)) if !group.levels().is_empty() => {
                    name = group.picture()["name"].as_str().map(|name| name.trim().to_owned());
                }
                // It is no picture.
                Ok(_) => continue,
                // What is wrong with a damaged one is said when somebody opens it.
                Err(_) => {}
            }
        }
        images.push(ImageRef { path, name });
    }
    Ok(images)
}

/// A group with its metadata files: `zarr.json` since Zarr v3, `.zgroup` and `.zattrs` before.
struct Group {
    path: String,
    is_v3: bool,
    files: BTreeMap<String, String>,
    /// The attributes of OME-Zarr.
    ome: Value,
}

impl Group {
    /// `None` if there is no group with this path.
    fn read(folder: &Folder, path: &str) -> Result<Option<Self>> {
        let mut group =
            Self { path: path.to_owned(), is_v3: false, files: BTreeMap::new(), ome: Value::Null };
        for name in ["zarr.json", ".zgroup", ".zattrs"] {
            let file = join(path, name);
            let Some(text) = read(folder, &file)? else { continue };
            let mut attributes = parse(&text).with_context(|| format!("{file} is no JSON"))?;
            group.files.insert(file, text);
            group.is_v3 = name == "zarr.json";
            if group.is_v3 {
                attributes = attributes.get_mut("attributes").map(Value::take).unwrap_or_default();
            }
            // They are below "ome" since version 0.5 of OME-Zarr.
            let is_below = attributes["ome"].is_object();
            group.ome = if is_below { attributes["ome"].take() } else { attributes };
            if group.is_v3 {
                break;
            }
        }
        Ok((!group.files.is_empty()).then_some(group))
    }

    fn picture(&self) -> &Value {
        &self.ome["multiscales"][0]
    }

    /// The paths of the arrays, finest first. A group that is no picture has none.
    fn levels(&self) -> Vec<String> {
        let datasets = self.picture()["datasets"].as_array().into_iter().flatten();
        let paths = datasets.filter_map(|dataset| dataset["path"].as_str()).map(str::trim);
        paths.filter(|path| !path.is_empty()).map(str::to_owned).collect()
    }
}

/// Refuses an array of Zarr v2 with its chunks in folders, such as `0/0/0`, if its metadata does
/// not say so. The reader would look for `0.0.0`, find nothing, and show an empty picture.
fn check_separator(folder: &Folder, path: &str, array: &Value) -> Result<()> {
    ensure!(
        array["dimension_separator"] == "/" || !folder.has_numbered_folders(path)?,
        "the chunks are in folders, but \"dimension_separator\" is not \"/\""
    );
    Ok(())
}

/// The text of a metadata file, or `None` if there is no such file.
fn read(folder: &Folder, path: &str) -> Result<Option<String>> {
    let Some(content) = folder.read(path, None, FILE_BYTES)? else { return Ok(None) };
    String::from_utf8(content).map(Some).with_context(|| format!("{path} is no text"))
}

/// Brings a path from a file into the spelling that the reader looks it up by, without empty
/// parts and ".". It must not leave the store.
fn inside(path: &str) -> Result<String> {
    let leaves = path.starts_with('/') || path.split('/').any(|part| part == "..");
    ensure!(!leaves, "the path {path:?} leads out of it");
    let parts: Vec<_> = path.split('/').filter(|part| !matches!(*part, "" | ".")).collect();
    Ok(parts.join("/"))
}

fn join(parent: &str, name: &str) -> String {
    let parts: Vec<_> = [parent, name].into_iter().filter(|part| !part.is_empty()).collect();
    parts.join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_from_a_file_is_spelled_in_one_way() {
        for (path, plain) in [("0", "0"), ("./a//b/", "a/b"), ("", ""), ("..a/b..", "..a/b..")] {
            assert_eq!(inside(path).ok().as_deref(), Some(plain), "{path}");
        }
        for path in ["..", "../0", "0/../..", "0/..", "/", "/0"] {
            assert!(inside(path).is_err(), "{path}");
        }
    }
}
