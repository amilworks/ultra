//! Reads the objects of a store from a folder.
//!
//! The folder is somebody else's, and so are the paths in its metadata. Nothing outside it is
//! read: a path consists of plain names, and none of them may be a link. This is no protection
//! from somebody who exchanges files for links while they are read.

use std::{
    fs::{self, File, Metadata},
    io::{ErrorKind, Read as _, Seek as _, SeekFrom},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use anyhow::{Context as _, Result, bail, ensure};
use lens_data::ByteRange;

/// A store in a folder. Threads share it.
#[derive(Debug)]
pub(crate) struct Folder {
    root: PathBuf,
    requests: AtomicU64,
    bytes: AtomicU64,
}

impl Folder {
    /// Opens a folder. The path to it is the user's own and may lead over links.
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let root = path.canonicalize()?;
        ensure!(root.is_dir(), "it is not a folder");
        Ok(Self { root, requests: AtomicU64::new(0), bytes: AtomicU64::new(0) })
    }

    /// Objects that were asked for, and bytes that were read.
    pub(crate) fn traffic(&self) -> (u64, u64) {
        (self.requests.load(Ordering::Relaxed), self.bytes.load(Ordering::Relaxed))
    }

    /// Reads an object or a part of it, at most `limit` bytes. `None` if there is none.
    pub(crate) fn read(
        &self,
        path: &str,
        range: Option<ByteRange>,
        limit: u64,
    ) -> Result<Option<Vec<u8>>> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let Some((place, entry)) = self.find(path)? else { return Ok(None) };
        // Opening anything else than a file may wait for ever.
        ensure!(entry.is_file(), "{path} is not a file");
        let content = read_part(&place, entry.len(), range, limit);
        let content = content.with_context(|| path.to_owned())?;
        self.bytes.fetch_add(content.len() as u64, Ordering::Relaxed);
        Ok(Some(content))
    }

    /// Whether there is a folder with this path.
    pub(crate) fn has_folder(&self, path: &str) -> bool {
        matches!(self.find(path), Ok(Some((_, entry))) if entry.is_dir())
    }

    /// Whether there is a folder with this path that has others in it.
    pub(crate) fn has_folders(&self, path: &str) -> bool {
        let Ok(Some((place, entry))) = self.find(path) else { return false };
        let entries = entry.is_dir().then(|| fs::read_dir(place)).and_then(Result::ok);
        let mut kinds = entries.into_iter().flatten().flatten().map(|entry| entry.file_type());
        kinds.any(|kind| kind.is_ok_and(|kind| kind.is_dir()))
    }

    /// Whether a folder has folders in it whose names are numbers. "" is the store itself.
    pub(crate) fn has_numbered_folders(&self, path: &str) -> Result<bool> {
        let place = match path {
            "" => self.root.clone(),
            _ => self.find(path)?.with_context(|| format!("there is no {path}"))?.0,
        };
        for entry in fs::read_dir(place).with_context(|| path.to_owned())? {
            let entry = entry.with_context(|| path.to_owned())?;
            let name = entry.file_name();
            let is_number = name.to_str().is_some_and(|name| name.parse::<u32>().is_ok());
            if is_number && entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Goes to an object name by name. `None` if there is nothing.
    fn find(&self, path: &str) -> Result<Option<(PathBuf, Metadata)>> {
        let mut place = self.root.clone();
        let mut found = None;
        for name in path.split('/') {
            let is_plain = Path::new(name).components().eq([Component::Normal(name.as_ref())]);
            ensure!(is_plain, "{path:?} is no path inside the folder");
            place.push(name);
            match fs::symlink_metadata(&place) {
                Ok(entry) if entry.is_symlink() => {
                    bail!("{path} is behind a link, and links are not followed")
                }
                Ok(entry) => found = Some(entry),
                Err(error) => match error.kind() {
                    ErrorKind::NotFound | ErrorKind::NotADirectory => return Ok(None),
                    _ => return Err(error).with_context(|| path.to_owned()),
                },
            }
        }
        Ok(found.map(|entry| (place, entry)))
    }
}

/// Reads a part of a file of this size.
fn read_part(place: &Path, size: u64, range: Option<ByteRange>, limit: u64) -> Result<Vec<u8>> {
    let part = match range {
        None => Some((0, size)),
        Some(ByteRange::First { most }) => Some((0, size.min(most))),
        Some(ByteRange::From { offset, length }) => Some((offset, length)),
        Some(ByteRange::Last { length }) => size.checked_sub(length).map(|start| (start, length)),
    };
    let part =
        part.filter(|(start, length)| start.checked_add(*length).is_some_and(|end| end <= size));
    let (start, length) = part.context("it ends too early")?;
    ensure!(length <= limit, "it has {length} bytes, and at most {limit} make sense");
    let mut content = Vec::with_capacity(usize::try_from(length)?);
    let mut file = File::open(place)?;
    file.seek(SeekFrom::Start(start))?;
    file.take(length).read_to_end(&mut content)?;
    ensure!(content.len() as u64 == length, "it ends too early");
    Ok(content)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The folder of this crate.
    fn folder() -> Folder {
        Folder::open(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap()
    }

    #[test]
    fn a_path_cannot_leave_the_folder() {
        let folder = folder();
        assert!(folder.read("src/main.rs", None, 1 << 20).unwrap().is_some());
        assert!(folder.read("src/none.rs", None, 1 << 20).unwrap().is_none());
        assert!(folder.read("src/main.rs/none", None, 1 << 20).unwrap().is_none());
        let absolute = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        for path in [
            "../lens-core/Cargo.toml",
            "src/../../lens-core/Cargo.toml",
            "src/../Cargo.toml",
            absolute,
            "/Cargo.toml",
            "src//main.rs",
            "./Cargo.toml",
            "Cargo.toml/",
            "src",
            "",
            "Cargo.toml\0",
        ] {
            assert!(folder.read(path, None, 1 << 20).is_err(), "{path:?}");
        }
    }

    #[test]
    fn what_the_system_cannot_look_for_does_not_count_as_missing() {
        let too_long = "a".repeat(300);
        assert!(folder().read(&too_long, None, 1 << 20).is_err());
    }

    #[test]
    fn a_part_of_a_file_is_read_and_nothing_beyond_its_end() {
        let folder = folder();
        let read = |range, limit| folder.read("Cargo.toml", range, limit);
        let whole = read(None, 1 << 20).unwrap().unwrap();
        let size = whole.len() as u64;
        let from = |offset, length| Some(ByteRange::From { offset, length });
        let last = |length| Some(ByteRange::Last { length });
        assert_eq!(read(from(1, 7), 7).unwrap().unwrap(), b"package");
        let first = |most| Some(ByteRange::First { most });
        assert_eq!(read(first(8), 8).unwrap().unwrap(), b"[package");
        assert_eq!(read(first(size + 1), size).unwrap().unwrap(), whole, "all there is");
        assert_eq!(read(last(size - 1), size).unwrap().unwrap(), whole[1..]);
        for (range, limit) in [
            (from(1, 7), 6),
            (None, size - 1),
            (from(1, size), u64::MAX),
            (from(0, 1 << 62), u64::MAX),
            (from(u64::MAX, 2), u64::MAX),
            (last(size + 1), u64::MAX),
        ] {
            assert!(read(range, limit).is_err(), "{range:?}, at most {limit}");
        }
        assert_eq!(folder.traffic(), (11, 3 * size + 14));
    }
}
