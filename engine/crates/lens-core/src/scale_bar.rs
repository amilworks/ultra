//! Scale bars: a round length, drawn exactly as long as it says.

use serde::{Deserialize, Serialize};

/// A scale bar.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScaleBar {
    /// What it says, such as `50 µm`.
    pub label: String,
    /// How long it is, in logical pixels.
    pub pixels: f64,
}

/// Units of length with their size in metres. The first name is the one shown.
const LENGTHS: [(&[&str], f64); 11] = [
    (&["pm", "picometer", "picometre"], 1e-12),
    (&["Å", "angstrom", "ångström"], 1e-10),
    (&["nm", "nanometer", "nanometre"], 1e-9),
    (&["µm", "μm", "um", "micron", "microns", "micrometer", "micrometre"], 1e-6),
    (&["mm", "millimeter", "millimetre"], 1e-3),
    (&["cm", "centimeter", "centimetre"], 1e-2),
    (&["in", "inch"], 0.0254),
    (&["ft", "foot"], 0.3048),
    (&["m", "meter", "metre"], 1.0),
    (&["km", "kilometer", "kilometre"], 1e3),
    (&["mi", "mile"], 1609.344),
];

/// Units of time. The first name is the one shown.
const TIMES: [&[&str]; 7] = [
    &["ns", "nanosecond", "nanoseconds"],
    &["µs", "μs", "us", "microsecond", "microseconds"],
    &["ms", "millisecond", "milliseconds"],
    &["s", "sec", "second", "seconds"],
    &["min", "minute", "minutes"],
    &["h", "hour", "hours"],
    &["d", "day", "days"],
];

/// The units a length may be promoted to when it gets long or short.
const LADDER: [(&str, f64); 6] =
    [("pm", 1e-12), ("nm", 1e-9), ("µm", 1e-6), ("mm", 1e-3), ("m", 1.0), ("km", 1e3)];

/// The words that stand in for a unit have a plural, and this is what one of them is called.
const COUNTED: [(&str, &str); 2] = [("voxels", "voxel"), ("units", "unit")];

fn metres(unit: &str) -> Option<(&'static str, f64)> {
    LENGTHS.iter().find_map(|(names, size)| {
        let known = names.iter().any(|name| *name == unit || name.eq_ignore_ascii_case(unit));
        known.then(|| names.first().map(|name| (*name, *size)))?
    })
}

/// The size of a unit of length in metres, or `None` for a unit that is not a length.
#[must_use]
pub fn length_in_metres(unit: &str) -> Option<f64> {
    metres(unit).map(|(_, size)| size)
}

/// The short form of a unit of length or time, such as `µm` for `micrometer`. Unknown units
/// are returned as they are.
#[must_use]
pub fn unit_symbol(unit: &str) -> &str {
    let length = metres(unit).map(|(symbol, _)| symbol);
    let time = || {
        let is_known = |names: &&&[&str]| names.iter().any(|name| name.eq_ignore_ascii_case(unit));
        TIMES.iter().find(is_known).and_then(|names| names.first().copied())
    };
    length.or_else(time).unwrap_or(unit)
}

/// The largest of 1, 2 and 5 times a power of ten that is not above `limit`.
#[must_use]
pub fn round_length(limit: f64) -> Option<f64> {
    if !limit.is_finite() || limit <= 0.0 {
        return None;
    }
    let power = 10_f64.powf(limit.log10().floor());
    // The logarithm of 1000 may come out just below 3.
    [10.0, 5.0, 2.0, 1.0, 0.5]
        .into_iter()
        .map(|step| step * power)
        .find(|length| *length <= limit * (1.0 + 1e-9))
}

/// Writes a length in the unit that keeps the number readable.
///
/// ```
/// use lens_core::scale_bar::format_length;
/// assert_eq!(format_length(50_000.0, "micrometer"), "50 mm");
/// assert_eq!(format_length(0.2, "um"), "200 nm");
/// assert_eq!(format_length(2000.0, "px"), "2000 px");
/// ```
#[must_use]
pub fn format_length(length: f64, unit: &str) -> String {
    let Some((symbol, size)) = metres(unit) else {
        let number = format_number(length);
        let single = COUNTED.iter().find(|(many, _)| number == "1" && *many == unit);
        return format!("{number} {}", single.map_or(unit, |(_, one)| one));
    };
    let in_metres = length * size;
    // Keep the file's own unit while the number is easy to read.
    if (1.0..1000.0).contains(&length.abs()) || length == 0.0 {
        return format!("{} {symbol}", format_number(length));
    }
    let (symbol, size) = LADDER
        .iter()
        .rev()
        .find(|(_, size)| in_metres.abs() >= size * (1.0 - 1e-9))
        .copied()
        .unwrap_or((symbol, size));
    format!("{} {symbol}", format_number(in_metres / size))
}

/// Writes a number with at most four significant digits and no trailing zeros.
fn format_number(value: f64) -> String {
    if value == 0.0 {
        return "0".to_owned();
    }
    if !(1e-4..1e6).contains(&value.abs()) {
        return format!("{value:.3e}");
    }
    let mut decimals = 3_usize;
    let mut rest = value.abs();
    while rest >= 10.0 && decimals > 0 {
        rest /= 10.0;
        decimals -= 1;
    }
    while rest < 1.0 && decimals < 8 {
        rest *= 10.0;
        decimals += 1;
    }
    let text = format!("{value:.decimals$}");
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        text
    }
}

impl ScaleBar {
    /// The longest round bar that is at most `max_pixels` long.
    ///
    /// `per_pixel` is world units per logical pixel. `None` when that is not a
    /// usable number.
    #[must_use]
    pub fn new(per_pixel: f64, unit: &str, max_pixels: f64) -> Option<Self> {
        let length = round_length(per_pixel * max_pixels)?;
        Some(Self { label: format_length(length, unit), pixels: length / per_pixel })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn bar(per_pixel: f64, unit: &str) -> (String, f64) {
        let bar = ScaleBar::new(per_pixel, unit, 120.0).unwrap();
        (bar.label, bar.pixels)
    }

    #[test]
    fn bars_are_round_and_promoted() {
        // Contract C52.
        let (label, pixels) = bar(0.5, "m");
        assert_eq!(label, "50 m");
        assert!((pixels - 100.0).abs() < 1e-9);
        let (label, pixels) = bar(500.0, "um");
        assert_eq!(label, "50 mm");
        assert!((pixels - 100.0).abs() < 1e-6);
        assert_eq!([bar(5.0, "um").0, bar(10.0, "um").0], ["500 µm", "1 mm"]);
    }

    #[test]
    fn long_unit_names_are_understood() {
        // Contract C48: NGFF writes units out.
        assert_eq!(bar(1.0, "micrometer").0, "100 µm");
        assert_eq!(bar(0.001, "micrometer").0, "100 nm");
        assert_eq!(unit_symbol("nanometer"), "nm");
        assert_eq!(unit_symbol("furlong"), "furlong");
        assert_eq!(["second", "millisecond", "minute"].map(unit_symbol), ["s", "ms", "min"]);
    }

    #[test]
    fn samples_are_counted_and_never_promoted() {
        assert_eq!(bar(1.0, "px").0, "100 px");
        assert_eq!(bar(100.0, "voxels").0, "10000 voxels");
        assert_eq!(bar(0.01, "voxels").0, "1 voxel");
        assert_eq!([bar(0.01, "units").0, bar(0.01, "px").0], ["1 unit", "1 px"]);
        assert_eq!(bar(0.001, "voxels").0, "0.1 voxels");
        assert_eq!(ScaleBar::new(0.0, "px", 120.0), None);
        assert_eq!(ScaleBar::new(f64::NAN, "px", 120.0), None);
    }

    #[test]
    fn numbers_are_short() {
        assert_eq!(format_number(0.25), "0.25");
        assert_eq!(format_number(123.456), "123.5");
        assert_eq!(format_number(3e-7), "3.000e-7");
        assert_eq!(format_number(1000.0), "1000");
        assert_eq!(format_number(-12.5), "-12.5");
    }

    proptest! {
        #[test]
        fn a_bar_is_as_long_as_it_says_and_fits(per_pixel in 1e-9_f64..1e9) {
            let bar = ScaleBar::new(per_pixel, "px", 120.0).unwrap();
            prop_assert!(bar.pixels <= 120.0 * (1.0 + 1e-6));
            prop_assert!(bar.pixels >= 120.0 / 2.5 * (1.0 - 1e-6));
        }
    }
}
