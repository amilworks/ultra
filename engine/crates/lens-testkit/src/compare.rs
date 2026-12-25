//! Compares pictures, and saves them when they differ too much.

use std::{fs, path::PathBuf};

use lens_core::{glam::UVec2, picture::Picture};

/// How much two pictures may differ. `docs/picture.md` states the values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    /// Allowed difference of a component, of 255.
    pub limit: u8,
    /// Part of the pixels that may exceed the limit.
    pub outliers: f64,
    /// Allowed average difference of red, green and blue, of 255.
    pub mean: f64,
}

impl Tolerance {
    /// Label slices, and nearest sampling in a window 255 codes wide.
    pub const NONE: Self = Self { limit: 0, outliers: 0.0, mean: 0.0 };
    /// Other slices.
    pub const SLICE: Self = Self { limit: 1, outliers: 0.0, mean: 0.05 };
    /// Maximum and mean projections of a volume.
    pub const PROJECTION: Self = Self { limit: 1, outliers: 0.001, mean: 0.05 };
    /// Lit volumes and label volumes.
    pub const SHADED: Self = Self { limit: 2, outliers: 0.001, mean: 0.05 };
}

/// How much two pictures differ.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Difference {
    /// The largest difference of a component.
    pub worst: u8,
    /// Pixels in which a component differs by more than the limit.
    pub outliers: usize,
    /// The average over red, green and blue. Pictures have no holes, so opacity would only
    /// make it look smaller.
    pub mean: f64,
    /// A pixel with the largest difference.
    pub at: UVec2,
}

/// Compares two pictures of the same size.
///
/// # Panics
/// When the sizes differ.
#[must_use]
pub fn difference(expected: &Picture, actual: &Picture, limit: u8) -> Difference {
    assert_eq!(expected.size(), actual.size(), "the pictures have different sizes");
    let mut out = Difference::default();
    let mut sum = 0_u64;
    let width = expected.size().x.max(1) as usize;
    for (i, (a, b)) in expected.pixels().iter().zip(actual.pixels()).enumerate() {
        let mut worst = 0;
        for (component, (a, b)) in a.iter().zip(b).enumerate() {
            let d = a.abs_diff(*b);
            sum += if component < 3 { u64::from(d) } else { 0 };
            worst = worst.max(d);
        }
        out.outliers += usize::from(worst > limit);
        if worst > out.worst {
            out.worst = worst;
            let place = |n: usize| u32::try_from(n).unwrap();
            out.at = UVec2::new(place(i % width), place(i / width));
        }
    }
    let components = expected.pixels().len().max(1) as u64 * 3;
    out.mean = lens_core::num::count(sum) / lens_core::num::count(components);
    out
}

/// Fails with numbers, and with pictures in `target/pictures/`, if two pictures differ
/// more than allowed.
///
/// # Panics
/// That is its purpose.
pub fn assert_matches(name: &str, expected: &Picture, actual: &Picture, tolerance: Tolerance) {
    let found = difference(expected, actual, tolerance.limit);
    let pixels = lens_core::num::count(expected.pixels().len() as u64);
    let share = lens_core::num::count(found.outliers as u64) / pixels.max(1.0);
    if share <= tolerance.outliers && found.mean <= tolerance.mean {
        return;
    }
    let enlarged = expected.pixels().iter().zip(actual.pixels()).map(|(a, b)| {
        let [r, g, b, _] = [0, 1, 2, 3].map(|i| {
            let d = a.get(i).zip(b.get(i)).map_or(0, |(a, b)| a.abs_diff(*b));
            if d == 0 { 0 } else { d.saturating_mul(20).max(60) }
        });
        [r, g, b, 255]
    });
    let enlarged = Picture::from_pixels(expected.size(), enlarged.collect()).unwrap();
    let folder = save(&format!("{name}-expected"), expected);
    save(&format!("{name}-actual"), actual);
    save(&format!("{name}-difference"), &enlarged);
    let at = found.at;
    panic!(
        "{name}: {} of {pixels} pixels differ by more than {}, the worst by {} at {at} \
         (expected {:?}, found {:?}); on average by {:.4}. Allowed: {tolerance:?}.\nSee {}",
        found.outliers,
        tolerance.limit,
        found.worst,
        expected.get(at.x, at.y),
        actual.get(at.x, at.y),
        found.mean,
        folder.display(),
    );
}

/// Writes a picture as PNG into `target/pictures/` and returns the path.
///
/// # Panics
/// When the file cannot be written.
pub fn save(name: &str, picture: &Picture) -> PathBuf {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/pictures");
    fs::create_dir_all(folder).unwrap();
    let path = PathBuf::from(folder).join(format!("{name}.png"));
    let file = fs::File::create(&path).unwrap();
    let mut encoder = png::Encoder::new(file, picture.size().x, picture.size().y);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header().unwrap().write_image_data(picture.pixels().as_flattened()).unwrap();
    path
}
