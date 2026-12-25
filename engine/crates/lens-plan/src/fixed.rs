//! Numbers that shaders can add up without rounding.

/// A number with 32 bits after the point.
///
/// Shaders have only `f32`, whose 24 bits leave 7 for the place inside a sample once a
/// picture is 100,000 samples wide. A slice therefore tells the shader its positions as
/// whole part and fraction, and the shader adds them as integers. The result is exact to
/// 2^-32 of a sample, plus 2^-33 for every pixel from the edge: at 16,000 pixels far below
/// what `docs/picture.md` allows for deciding on edges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Fixed(i64);

impl Fixed {
    const ONE: f64 = 4_294_967_296.0;

    /// The nearest such number, limited to the range of `i32`.
    #[expect(clippy::cast_possible_truncation, reason = "`as` saturates, which is the intent")]
    #[must_use]
    pub fn new(value: f64) -> Self {
        Self((value * Self::ONE).round() as i64)
    }

    /// The whole part, rounded down.
    #[must_use]
    pub const fn whole(self) -> i32 {
        (self.0 >> 32) as i32
    }

    /// The rest, in multiples of 2^-32.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the lower 32 bits are the intent"
    )]
    #[must_use]
    pub const fn fraction(self) -> u32 {
        self.0 as u32
    }

    /// The number as `f64`.
    #[must_use]
    pub fn value(self) -> f64 {
        f64::from(self.whole()) + f64::from(self.fraction()) / Self::ONE
    }

    /// `self + step · pixel` for a pixel below 65,536, in the operations that WGSL has.
    ///
    /// Shaders do the same with `u32` and `i32`. Products of 16-bit halves cannot
    /// overflow.
    #[expect(clippy::cast_possible_wrap, reason = "wrapping is what the shader does")]
    #[must_use]
    pub const fn along(self, step: Self, pixel: u32) -> Self {
        let (f, s) = (self.fraction(), step.fraction());
        let low = (s & 0xffff) * pixel + (f & 0xffff);
        let high = (s >> 16) * pixel + (f >> 16) + (low >> 16);
        let fraction = ((high & 0xffff) << 16) | (low & 0xffff);
        let whole = self
            .whole()
            .wrapping_add(step.whole().wrapping_mul(pixel as i32))
            .wrapping_add((high >> 16) as i32);
        Self(((whole as i64) << 32) | fraction as i64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn negative_numbers_have_a_positive_rest() {
        let number = Fixed::new(-0.25);
        assert_eq!((number.whole(), number.fraction()), (-1, 0xc000_0000));
        assert_eq!(number.value(), -0.25);
    }

    #[test]
    fn numbers_out_of_range_are_limited() {
        assert_eq!(Fixed::new(1e30).whole(), i32::MAX);
        assert_eq!(Fixed::new(-1e30).whole(), i32::MIN);
        assert_eq!(Fixed::new(f64::NAN), Fixed::default());
    }

    proptest! {
        #[test]
        fn the_shader_way_is_exact(
            start in -1e6_f64..1e6, step in -300.0_f64..300.0, pixel in 0_u32..65_536,
        ) {
            let (start, step) = (Fixed::new(start), Fixed::new(step));
            let there = start.along(step, pixel);
            prop_assert_eq!(there.0, start.0 + step.0 * i64::from(pixel));
        }

        #[test]
        fn a_wide_picture_stays_exact_enough(
            corner in 0.0_f64..16e6, step in 0.01_f64..64.0, pixel in 0_u32..16_384,
        ) {
            let there = Fixed::new(corner).along(Fixed::new(step), pixel).value();
            prop_assert!((there - (corner + step * f64::from(pixel))).abs() < 1e-5);
        }
    }
}
