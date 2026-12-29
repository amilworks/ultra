//! Colours for channels, colour maps and labels.
//!
//! All colours are sRGB **code values**, the numbers in `#rrggbb`. Channels are
//! mixed by adding code values and limiting the sum to 1, which is what the
//! server's previews, ImageJ and napari do. A single grey channel therefore shows
//! exactly the grey level that [`crate::tone`] defines.

mod tables;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::num;

/// A colour written in a form that is not `#rrggbb`.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("{0:?} is not a colour like #1e90ff")]
pub struct ParseColorError(String);

/// An sRGB colour with 8 bits per component. Serialised as `"#rrggbb"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Rgb(pub [u8; 3]);

impl Rgb {
    /// `#ffffff`.
    pub const WHITE: Self = Self([255; 3]);
    /// `#000000`.
    pub const BLACK: Self = Self([0; 3]);

    /// The components from 0 to 1.
    #[must_use]
    pub fn unit(self) -> [f64; 3] {
        self.0.map(|c| f64::from(c) / 255.0)
    }

    /// Whether two channels in these colours are hard to tell apart.
    ///
    /// Channels are added, so it is not enough that the eye can tell the colours from each other:
    /// where there is cyan, more green is not seen.
    pub(crate) fn is_near(self, other: Self) -> bool {
        const NEAR: u16 = 180;
        let apart = self.0.iter().zip(other.0).map(|(a, b)| u16::from(a.abs_diff(b)));
        apart.sum::<u16>() < NEAR
    }
}

impl From<Rgb> for String {
    fn from(color: Rgb) -> Self {
        let [r, g, b] = color.0;
        format!("#{r:02x}{g:02x}{b:02x}")
    }
}

impl TryFrom<String> for Rgb {
    type Error = ParseColorError;

    /// Accepts `#rrggbb` and `rrggbb`, in either case.
    fn try_from(text: String) -> Result<Self, ParseColorError> {
        let digits = text.strip_prefix('#').unwrap_or(&text);
        if digits.len() != 6 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(ParseColorError(text));
        }
        let value = u32::from_str_radix(digits, 16).map_err(|_| ParseColorError(text))?;
        let [_, r, g, b] = value.to_be_bytes();
        Ok(Self([r, g, b]))
    }
}

/// A colour map: brightness 0..1 to colour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ColorMap {
    /// Black to white.
    #[default]
    Gray,
    /// Perceptually even, dark blue to yellow.
    Viridis,
    /// Black over purple to near white.
    Magma,
    /// Black over red to yellow.
    Inferno,
    /// Blue over purple to yellow.
    Plasma,
    /// Blue to yellow, chosen for readers with colour-vision deficiency.
    Cividis,
    /// Blue over grey to red, for values with a meaningful middle.
    Coolwarm,
}

impl ColorMap {
    /// Every map, in the order the interface lists them.
    pub const ALL: [Self; 7] = [
        Self::Gray,
        Self::Viridis,
        Self::Magma,
        Self::Inferno,
        Self::Plasma,
        Self::Cividis,
        Self::Coolwarm,
    ];

    /// The colour of a brightness from 0 to 1, linear between the entries of the table.
    /// Components 0..1.
    #[must_use]
    pub fn at(self, n: f64) -> [f64; 3] {
        match self {
            Self::Gray => [n.clamp(0.0, 1.0); 3],
            Self::Viridis => look_up(&tables::VIRIDIS, n),
            Self::Magma => look_up(&tables::MAGMA, n),
            Self::Inferno => look_up(&tables::INFERNO, n),
            Self::Plasma => look_up(&tables::PLASMA, n),
            Self::Cividis => look_up(&tables::CIVIDIS, n),
            Self::Coolwarm => look_up(&tables::COOLWARM, n),
        }
    }

    /// The 256 colours of the map. Entry `i` is the colour of brightness `i / 255`.
    #[must_use]
    pub fn table(self) -> [[u8; 3]; 256] {
        match self {
            Self::Gray => {
                let mut table = [[0; 3]; 256];
                for (value, entry) in (0..=u8::MAX).zip(&mut table) {
                    *entry = [value; 3];
                }
                table
            }
            Self::Viridis => tables::VIRIDIS,
            Self::Magma => tables::MAGMA,
            Self::Inferno => tables::INFERNO,
            Self::Plasma => tables::PLASMA,
            Self::Cividis => tables::CIVIDIS,
            Self::Coolwarm => tables::COOLWARM,
        }
    }
}

/// Looks a brightness up in a table, linear between entries.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the position is limited to 0..=255 first"
)]
fn look_up(table: &[[u8; 3]; 256], n: f64) -> [f64; 3] {
    let position = n.clamp(0.0, 1.0) * 255.0;
    let index = position.floor() as usize;
    let fraction = position - position.floor();
    let low = table.get(index).copied().unwrap_or_default();
    let high = table.get(index + 1).copied().unwrap_or(low);
    let mut out = [0.0; 3];
    for ((out, a), b) in out.iter_mut().zip(low).zip(high) {
        *out = (f64::from(a) + (f64::from(b) - f64::from(a)) * fraction) / 255.0;
    }
    out
}

/// The colours of a colour picture's channels.
pub(crate) const PURE_COLORS: [Rgb; 3] = [Rgb([255, 0, 0]), Rgb([0, 255, 0]), Rgb([0, 0, 255])];

/// Colours for channels that have none, in the order in which they are given away.
pub const CHANNEL_COLORS: [Rgb; 8] = [
    Rgb([0x1e, 0x90, 0xff]),
    Rgb([0x00, 0xff, 0x66]),
    Rgb([0xff, 0x3b, 0x3b]),
    Rgb([0xff, 0x00, 0xff]),
    Rgb([0xff, 0xd4, 0x00]),
    Rgb([0x00, 0xe5, 0xff]),
    Rgb([0xff, 0x8c, 0x1a]),
    Rgb([0xb0, 0x7c, 0xff]),
];

/// What a slice shows instead of a value below the window of its channel, and above it.
///
/// Light blue and pink. They can be told from each other, from every grey, from both ends of
/// every colour map and from every colour in [`CHANNEL_COLORS`], also by people who see red,
/// green or blue less well.
pub const MARKS: [Rgb; 2] = [Rgb([0x55, 0xbb, 0xff]), Rgb([0xff, 0x44, 0x88])];

/// The label that a code stands for. A negative one keeps its 32 bits.
#[must_use]
pub fn label_of(code: f64) -> u32 {
    if code < 0.0 { num::floor_i32(code).cast_unsigned() } else { num::ceil_u32(code) }
}

/// The colours of labels: black for label 0, then those that the other labels take in turn.
pub const LABEL_COLORS: [[u8; 3]; 512] = tables::LABELS;

/// The colour of a label. Label 0 is empty and has none.
///
/// Labels 511 apart share a colour, so identity must be read from the label, never
/// from its colour.
#[must_use]
pub fn label_color(label: u32) -> Option<Rgb> {
    let place = label.checked_sub(1)? % 511 + 1;
    LABEL_COLORS.get(place as usize).copied().map(Rgb)
}

#[cfg(test)]
mod tests {
    use glam::DVec3;

    use super::*;

    #[test]
    fn colours_read_and_write_as_hex() {
        assert_eq!(Rgb::try_from("#1E90ff".to_owned()), Ok(Rgb([30, 144, 255])));
        assert_eq!(Rgb::try_from("00ff66".to_owned()), Ok(Rgb([0, 255, 102])));
        assert_eq!(String::from(Rgb([30, 144, 255])), "#1e90ff");
        for bad in ["", "#fff", "#12345g", "red", "#1234567"] {
            assert!(Rgb::try_from(bad.to_owned()).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn colours_that_cannot_be_told_apart_are_near() {
        let [red, green, blue] = PURE_COLORS;
        let (cyan, yellow) = (Rgb([0, 255, 255]), Rgb([255, 255, 0]));
        // The first eight colours are blue, green, red, magenta, yellow, cyan, orange, violet.
        for (color, near) in [
            (red, &[2, 6][..]),
            (green, &[1]),
            (blue, &[0]),
            (cyan, &[0, 1, 5]),
            (yellow, &[4, 6]),
            (Rgb::WHITE, &[]),
            (Rgb::BLACK, &[]),
        ] {
            let is_near = |&n: &usize| CHANNEL_COLORS[n].is_near(color);
            assert_eq!((0..8).filter(is_near).collect::<Vec<_>>(), near, "{color:?}");
            assert!(color.is_near(color));
        }
        // The three with which most files begin are far from each other.
        let [first, second, third, ..] = CHANNEL_COLORS;
        assert!(!first.is_near(second) && !second.is_near(third) && !third.is_near(first));
    }

    #[test]
    fn tables_start_and_end_where_they_are_published_to() {
        let ends = |map: ColorMap| {
            let table = map.table();
            (table[0], table[255])
        };
        assert_eq!(ends(ColorMap::Gray), ([0; 3], [255; 3]));
        assert_eq!(ends(ColorMap::Viridis), ([68, 1, 84], [253, 231, 37]));
        assert_eq!(ends(ColorMap::Magma), ([0, 0, 4], [252, 253, 191]));
        assert_eq!(ends(ColorMap::Inferno), ([0, 0, 4], [252, 255, 164]));
        assert_eq!(ends(ColorMap::Cividis), ([0, 34, 78], [254, 232, 56]));
    }

    #[test]
    fn grey_maps_change_nothing() {
        let table = ColorMap::Gray.table();
        for n in [0.0, 0.1, 0.5, 0.999, 1.0] {
            for component in look_up(&table, n) {
                assert!((component - n).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn codes_of_every_type_are_labels() {
        assert_eq!(label_of(0.0), 0);
        assert_eq!(label_of(65_535.0), 65_535);
        assert_eq!(label_of(4_294_967_295.0), u32::MAX);
        assert_eq!(label_of(-1.0), u32::MAX);
        assert_eq!(label_of(-32_768.0), 0xffff_8000);
    }

    #[test]
    fn labels_can_be_seen_and_told_from_each_other() {
        // Contract C23.
        assert_eq!(label_color(0), None);
        assert_eq!(label_color(1), Some(Rgb([255, 75, 60])));
        assert_eq!(label_color(512), label_color(1));
        assert_eq!(label_color(u32::MAX), label_color(31));
        let linear = |Rgb(color): Rgb| {
            color.map(|c| {
                let c = f64::from(c) / 255.0;
                if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
            })
        };
        for label in 1..=511 {
            let [r, g, b] = linear(label_color(label).unwrap());
            let contrast = (0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05) / 0.05;
            assert!(contrast >= 4.49, "label {label}: {contrast}");
            for near in 1..=8 {
                let (Rgb(a), Rgb(b)) =
                    (label_color(label).unwrap(), label_color(label + near).unwrap());
                let difference: u32 = a.iter().zip(b).map(|(a, b)| u32::from(a.abs_diff(b))).sum();
                assert!(difference >= 60, "labels {label} and {}", label + near);
            }
        }
        // CIE L*a*b*, in which a distance of 2.3 can just be seen.
        let lab = |label: u32| {
            let [r, g, b] = linear(label_color(label).unwrap());
            let part = |[x, y, z]: [f64; 3], white: f64| {
                let t = (x * r + y * g + z * b) / white;
                if t > 216.0 / 24_389.0 { t.cbrt() } else { (24_389.0 / 27.0 * t + 16.0) / 116.0 }
            };
            let x = part([0.412_456, 0.357_576, 0.180_437], 0.950_47);
            let y = part([0.212_673, 0.715_152, 0.072_175], 1.0);
            let z = part([0.019_334, 0.119_192, 0.950_304], 1.088_83);
            DVec3::new(116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z))
        };
        let places: Vec<DVec3> = (1..=511).map(lab).collect();
        for (i, one) in places.iter().enumerate() {
            for (j, other) in places.iter().enumerate().take(i) {
                assert!(one.distance(*other) > 4.7, "labels {} and {}", i + 1, j + 1);
            }
        }
    }
}
