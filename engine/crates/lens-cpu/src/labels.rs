//! "Labels" in `docs/picture.md`.

use lens_core::{color::label_color, glam::DVec3};

/// Label 0 is empty.
pub(crate) const EMPTY: u32 = 0;

/// The colour of a label. Label 0 is black.
pub(crate) fn color(label: u32) -> DVec3 {
    label_color(label).map_or(DVec3::ZERO, |color| DVec3::from(color.unit()))
}
