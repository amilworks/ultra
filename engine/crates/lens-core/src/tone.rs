//! From stored number to grey level.
//!
//! The order is part of the definition, and every renderer follows it:
//!
//! 1. no-data test
//! 2. window, computed on codes
//! 3. clamp to 0..1
//! 4. gamma
//! 5. inversion
//! 6. colour map ([`crate::color`])
//! 7. channel mixing
//! 8. [`quantise`]
//!
//! Interpolation and projection come before all of this: they act on codes. In a slice, a window
//! without width comes before them: see [`CodeWindow::is_threshold`].

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::num::EDGE;

/// A value scale or window that cannot be used.
#[derive(Clone, Copy, Debug, PartialEq, Error)]
pub enum ToneError {
    /// The slope is zero or not finite, so codes cannot be recovered.
    #[error("value slope {0} is not a finite, non-zero number")]
    Slope(f64),
    /// The intercept is not finite.
    #[error("value intercept {0} is not finite")]
    Intercept(f64),
}

/// The linear map from stored codes to physical values.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ValueScale {
    slope: f64,
    intercept: f64,
}

impl Default for ValueScale {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl ValueScale {
    /// Codes are the physical values.
    pub const IDENTITY: Self = Self { slope: 1.0, intercept: 0.0 };

    /// `physical = slope * code + intercept`.
    ///
    /// # Errors
    /// The slope must be finite and not zero, the intercept finite.
    pub fn new(slope: f64, intercept: f64) -> Result<Self, ToneError> {
        if !slope.is_finite() || slope == 0.0 {
            return Err(ToneError::Slope(slope));
        }
        if !intercept.is_finite() {
            return Err(ToneError::Intercept(intercept));
        }
        Ok(Self { slope, intercept })
    }

    /// The slope.
    #[must_use]
    pub const fn slope(self) -> f64 {
        self.slope
    }

    /// The intercept.
    #[must_use]
    pub const fn intercept(self) -> f64 {
        self.intercept
    }

    /// The physical value of a code, or `None` if it is not a finite number.
    #[must_use]
    pub fn physical(self, code: f64) -> Option<f64> {
        let value = self.slope * code + self.intercept;
        value.is_finite().then_some(value)
    }

    /// The code that has this physical value.
    #[must_use]
    pub fn code(self, physical: f64) -> f64 {
        (physical - self.intercept) / self.slope
    }

    /// The window in code space.
    ///
    /// Each end is converted on its own. Subtracting physical values first would
    /// cancel to nothing when the intercept is large. A window without width keeps the
    /// smallest possible one, so that it still knows which direction is brighter.
    #[expect(clippy::float_cmp, reason = "only an exactly empty window needs help")]
    #[must_use]
    pub fn code_window(self, window: Window) -> CodeWindow {
        // A wider window has a gain that is no normal `f32`. GPUs take it for 0.
        let code = |physical| self.code(physical).clamp(-4e37, 4e37);
        let zero = code(window.low);
        let mut one = code(window.high);
        if one == zero {
            one = if self.slope > 0.0 { zero.next_up() } else { zero.next_down() };
        }
        CodeWindow { zero, one }
    }
}

/// A display window in physical units. `low` is drawn darkest, `high` brightest.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Window {
    /// The value at the dark end.
    pub low: f64,
    /// The value at the bright end.
    pub high: f64,
}

impl Window {
    /// A window from its two ends, in either order.
    #[must_use]
    pub fn new(a: f64, b: f64) -> Self {
        Self { low: a.min(b), high: a.max(b) }
    }

    /// Distance between the ends.
    #[must_use]
    pub fn width(self) -> f64 {
        self.high - self.low
    }
}

/// A window on codes: the code drawn as 0 and the code drawn as 1.
///
/// With a negative slope `zero` is the larger one. That alone makes a higher
/// physical value brighter, so no renderer needs a rule for negative slopes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CodeWindow {
    /// The code drawn darkest.
    pub zero: f64,
    /// The code drawn brightest.
    pub one: f64,
}

impl CodeWindow {
    /// The factor that turns `code - zero` into 0..1. It is negative when a higher
    /// code is darker.
    ///
    /// A window without width is a threshold: everything above it is 1. The
    /// factor is then large but finite, which gives the same result in a shader.
    #[must_use]
    pub fn gain(self) -> f64 {
        let width = self.one - self.zero;
        if width == 0.0 { 1e30 } else { (1.0 / width).clamp(-1e30, 1e30) }
    }

    /// Whether it has no width. Then it divides the codes in two: 1 for those above it and 0 for all
    /// others.
    ///
    /// An average of codes on both sides lies on one of them, and that says nothing about how many
    /// are on which. So slices compare every sample first and take the average of the answers.
    #[must_use]
    pub fn is_threshold(self) -> bool {
        [self.zero, self.zero.next_up(), self.zero.next_down()].contains(&self.one)
    }

    /// Where the code lies in the window. 0 and 1 are its ends.
    #[must_use]
    pub fn place(self, code: f64) -> f64 {
        (code - self.zero) * self.gain()
    }

    /// The same, limited to 0..1.
    #[must_use]
    pub fn normalise(self, code: f64) -> f64 {
        self.place(code).clamp(0.0, 1.0)
    }
}

/// So far a value has to lie from a window to be outside of it, as a part of its width. A flat
/// area that has exactly the value of an end must not get marks from rounding. One code is more
/// than this in every window on 16 bits.
pub const OUTSIDE: f64 = 1e-5;

/// Everything between a code and a normalised brightness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tone {
    /// The window on codes.
    pub window: CodeWindow,
    /// Display gamma. Values above 1 brighten the middle.
    pub gamma: f64,
    /// Swap dark and bright.
    pub invert: bool,
}

impl Tone {
    /// The smallest and largest gamma that is applied.
    pub const GAMMA_RANGE: (f64, f64) = (0.05, 8.0);

    /// The exponent applied to the normalised value: `1 / gamma`.
    #[must_use]
    pub fn exponent(self) -> f64 {
        let gamma = if self.gamma.is_finite() { self.gamma } else { 1.0 };
        1.0 / gamma.clamp(Self::GAMMA_RANGE.0, Self::GAMMA_RANGE.1)
    }

    /// The brightness of a code, from 0 to 1.
    #[must_use]
    pub fn apply(self, code: f64) -> f64 {
        let n = self.window.normalise(code).powf(self.exponent());
        if self.invert { 1.0 - n } else { n }
    }
}

/// Turns a brightness into an 8-bit value, halves up. A little more than a half is added, so
/// that rounding errors do not decide about values that lie exactly between two numbers.
///
/// Shaders do the same and write exactly `k / 255`, so the conversion built into
/// the GPU cannot round differently.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is limited to 0..=255 first"
)]
#[must_use]
pub fn quantise(n: f64) -> u8 {
    (n.clamp(0.0, 1.0) * 255.0 + 0.5 + EDGE).floor() as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn grey(slope: f64, intercept: f64, window: (f64, f64), invert: bool, code: f64) -> u8 {
        let scale = ValueScale::new(slope, intercept).unwrap();
        let tone =
            Tone { window: scale.code_window(Window::new(window.0, window.1)), gamma: 1.0, invert };
        quantise(tone.apply(code))
    }

    #[test]
    fn rescale_matches_the_nifti_cases() {
        // Contract C5.
        let ct = ValueScale::new(1.0, -1024.0).unwrap();
        assert_eq!(ct.physical(0.0), Some(-1024.0));
        assert_eq!(ct.physical(4000.0), Some(2976.0));
        assert_eq!(ct.physical(1104.0), Some(80.0));
        let scaled = ValueScale::new(2.5, 0.0).unwrap();
        assert_eq!(scaled.physical(100.0), Some(250.0));
        assert!((scaled.code(250.0) - 100.0).abs() < 1e-12);
        let overflow = ValueScale::new(f64::MAX, 0.0).unwrap();
        assert_eq!(overflow.physical(3.4e38), None);
    }

    #[test]
    fn unusable_scales_are_refused() {
        assert!(ValueScale::new(0.0, 1.0).is_err());
        assert!(ValueScale::new(f64::NAN, 1.0).is_err());
        assert!(ValueScale::new(1.0, f64::INFINITY).is_err());
    }

    #[test]
    fn windows_are_computed_on_codes() {
        // Contract C8. The last two columns are zero and one in codes.
        let cases = [
            (1.0, -1024.0, 40.0, 80.0, 1024.0, 1104.0),
            (2.0, 10.0, 30.0, 20.0, 5.0, 15.0),
            (-2.0, 100.0, 30.0, 20.0, 40.0, 30.0),
        ];
        for (slope, intercept, center, width, zero, one) in cases {
            let window = ValueScale::new(slope, intercept)
                .unwrap()
                .code_window(Window::new(center - width / 2.0, center + width / 2.0));
            assert_eq!((window.zero, window.one), (zero, one));
        }
    }

    #[test]
    fn a_large_intercept_does_not_erase_the_window() {
        let scale = ValueScale::new(1.0, 1e17).unwrap();
        let window = scale.code_window(Window { low: 1e17, high: 1e17 + 64.0 });
        assert!((window.normalise(32.0) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn the_widest_windows_have_a_gain_that_a_gpu_can_compute_with() {
        let widest = f64::from(f32::MAX);
        for (low, high) in [(-widest, widest), (0.0, widest), (-1e300, 1e300), (1e38, 1e39)] {
            for slope in [1.0, -1.0, 1e-3] {
                let scale = ValueScale::new(slope, 0.0).unwrap();
                let window = scale.code_window(Window { low, high });
                let gain = crate::num::narrow(window.gain());
                assert!(gain.is_normal(), "{low} to {high}, slope {slope}: {gain}");
            }
        }
    }

    #[test]
    fn higher_physical_values_are_brighter_whatever_the_slope() {
        // Contract C9.
        assert_eq!(grey(1.0, 0.0, (0.0, 100.0), false, 10.0), 26);
        assert_eq!(grey(2.0, -10.0, (10.0, 70.0), false, 10.0), 0);
        assert_eq!(grey(2.0, -10.0, (10.0, 70.0), false, 20.0), 85);
        assert_eq!(grey(2.0, -10.0, (10.0, 70.0), false, 40.0), 255);
        assert_eq!(grey(-2.0, 100.0, (20.0, 80.0), false, 10.0), 255);
        assert_eq!(grey(-2.0, 100.0, (20.0, 80.0), false, 40.0), 0);
        assert_eq!(grey(-2.0, 100.0, (20.0, 80.0), true, 10.0), 0);
        assert_eq!(grey(-2.0, 100.0, (20.0, 80.0), true, 40.0), 255);
    }

    #[test]
    fn gamma_comes_before_inversion() {
        // Contract C10.
        let window = CodeWindow { zero: 0.0, one: 1.0 };
        let plain = Tone { window, gamma: 2.0, invert: false };
        let inverted = Tone { invert: true, ..plain };
        assert_eq!(quantise(plain.apply(0.25)), 128);
        assert_eq!(quantise(inverted.apply(0.25)), 128); // 0.5 + 0.5 rounds up both ways
        assert_eq!(quantise(inverted.apply(0.16)), 153); // 1 - 0.4
    }

    #[test]
    fn quantising_rounds_halves_up() {
        // Contract C11.
        assert_eq!(quantise(0.5), 128);
        assert_eq!(quantise(-1.0), 0);
        assert_eq!(quantise(2.0), 255);
    }

    #[test]
    fn an_empty_window_knows_which_side_is_bright() {
        for (slope, codes) in [(2.0, [4.0, 5.0, 6.0]), (-2.0, [6.0, 5.0, 4.0])] {
            let scale = ValueScale::new(slope, 0.0).unwrap();
            let at = slope * 5.0;
            let window = scale.code_window(Window::new(at, at));
            assert_eq!(codes.map(|c| quantise(window.normalise(c))), [0, 0, 255]);
        }
    }

    #[test]
    fn only_a_window_without_width_is_a_threshold() {
        for (slope, value) in [1.0, -0.5, 0.01].into_iter().zip([1310.5, 0.0, -4e12]) {
            let scale = ValueScale::new(slope, 7.0).unwrap();
            assert!(scale.code_window(Window::new(value, value)).is_threshold());
            assert!(!scale.code_window(Window::new(value, value + 0.01)).is_threshold());
        }
    }

    #[test]
    fn tiny_and_empty_windows_still_work() {
        // Contract C7: heights from 0 to 3e-7 can be windowed.
        let tiny = CodeWindow { zero: 0.0, one: 3e-7 };
        assert!((tiny.normalise(1.5e-7) - 0.5).abs() < 1e-9);
        let step = CodeWindow { zero: 5.0, one: 5.0 };
        assert_eq!([4.0, 5.0, 5.001].map(|c| quantise(step.normalise(c))), [0, 0, 255]);
    }

    proptest! {
        #[test]
        fn physical_order_is_brightness_order(
            slope in prop_oneof![-50.0..-0.01, 0.01..50.0],
            intercept in -1e4..1e4,
            low in -1e4..1e4, width in 1.0..1e4,
            a in -32768_i32..32767, b in -32768_i32..32767,
        ) {
            let scale = ValueScale::new(slope, intercept).unwrap();
            let tone = Tone {
                window: scale.code_window(Window::new(low, low + width)),
                gamma: 1.0,
                invert: false,
            };
            let (a, b) = (f64::from(a), f64::from(b));
            if scale.physical(a) <= scale.physical(b) {
                prop_assert!(tone.apply(a) <= tone.apply(b));
            }
        }
    }
}
