//! The program `lens` as somebody uses it: a folder, a command line, and what comes out.
#![expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]

mod info;
mod pictures;
mod stores;
mod usage;

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use lens_core::{glam::UVec2, picture::Picture};
use serde_json::Value;

/// A folder for one test, which is empty at first and gone at the end.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_owned()
    }

    /// Writes a file, with the folders on the way to it.
    fn write(&self, name: &str, content: impl AsRef<[u8]>) -> String {
        let path = self.0.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, content).unwrap();
        self.path(name)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Changes a value in a metadata file.
fn set(folder: &Folder, file: &str, place: &str, value: Value) {
    let mut metadata: Value =
        serde_json::from_slice(&fs::read(folder.path(file)).unwrap()).unwrap();
    *metadata.pointer_mut(place).unwrap() = value;
    folder.write(file, metadata.to_string());
}

fn run(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lens")).args(arguments).output().unwrap()
}

/// Runs the program, which must succeed. Returns what it writes to standard output and to
/// standard error.
fn lens(arguments: &[&str]) -> (String, String) {
    let Output { status, stdout, stderr } = run(arguments);
    let remarks = String::from_utf8(stderr).unwrap();
    assert!(status.success(), "{arguments:?}: {remarks}");
    (String::from_utf8(stdout).unwrap(), remarks)
}

/// Draws a store of which there is nothing to remark. Returns the picture and what `--stats`
/// prints.
fn render(store: &str, picture: &str, options: &[&str]) -> (Picture, Value) {
    let (stats, remarks) = lens(&[&["render", store, picture, "--stats"], options].concat());
    assert_eq!(remarks, "", "{options:?}");
    (read(picture), serde_json::from_str(&stats).unwrap())
}

/// Reads a PNG of the program.
fn read(path: &str) -> Picture {
    let file = std::io::BufReader::new(fs::File::open(path).unwrap());
    let mut reader = png::Decoder::new(file).read_info().unwrap();
    let mut samples = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut samples).unwrap();
    assert!(reader.info().srgb.is_some(), "the file does not say what its numbers are");
    assert_eq!((info.color_type, info.bit_depth), (png::ColorType::Rgb, png::BitDepth::Eight));
    let pixels = samples.as_chunks::<3>().0.iter().map(|&[r, g, b]| [r, g, b, 255]).collect();
    Picture::from_pixels(UVec2::new(info.width, info.height), pixels).unwrap()
}
