//! Turns brightness and two differences of colour into red, green and blue.
//!
//! `docs/picture.md`, "Videos", defines it. Everything is computed in whole numbers, so that every
//! computer gets the same.

use std::ops::Range;

use lens_core::num;

use crate::picture::{ColorRow, Layout, Picture};

/// How a video writes its colours.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coding {
    /// How much of the brightness is red, from 0 to 1.
    pub red: f64,
    /// How much of the brightness is blue, from 0 to 1.
    pub blue: f64,
    /// Whether black is 0 and white 255, and not 16 and 235.
    pub is_full: bool,
}

/// Factors have so many binary places.
const PLACES: u32 = 16;
/// A sample of colour between others is counted in eighths: quarters of a row, halves of a column.
const EIGHTHS: i16 = 8;
/// No colour, in eighths.
const MIDDLE: i16 = 128 * EIGHTHS;

/// The factors of a [`Coding`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Factors {
    black: i32,
    brightness: i32,
    red_from_red: i32,
    green_from_blue: i32,
    green_from_red: i32,
    blue_from_blue: i32,
}

/// What blocks of up to so many pixels add up to can be multiplied in 32 bits.
const SMALL: u32 = 32;

impl Factors {
    /// The colours of blocks of `count` pixels. `sums` has their brightness, and blue and red in eighths.
    pub(crate) fn average(&self, sums: &[Vec<u32>; 3], count: u32, into: &mut [Vec<u8>; 3]) {
        let [light, blue, red] = sums;
        for samples in &mut *into {
            samples.clear();
            samples.resize(light.len(), 0);
        }
        if count > SMALL || !count.is_power_of_two() {
            (0..light.len()).for_each(|block| self.average_one(sums, block, count, into));
            return;
        }
        let places = PLACES + count.trailing_zeros();
        let count = count.cast_signed();
        let [reds, greens, blues] = into;
        let into = reds.iter_mut().zip(greens).zip(blues);
        for (((r, g), b), ((light, u), v)) in into.zip(light.iter().zip(blue).zip(red)) {
            let light = (light.cast_signed() - count * self.black) * self.brightness;
            let light = light + (1 << (places - 1));
            let [u, v] = [u, v].map(|sum| sum.cast_signed() - count * i32::from(MIDDLE));
            *r = byte((light + v * self.red_from_red) >> places);
            *g = byte((light + u * self.green_from_blue + v * self.green_from_red) >> places);
            *b = byte((light + u * self.blue_from_blue) >> places);
        }
    }

    /// The same for one block, which may be of any size.
    pub(crate) fn average_one(
        &self,
        sums: &[Vec<u32>; 3],
        block: usize,
        count: u32,
        into: &mut [Vec<u8>; 3],
    ) {
        let [light, u, v] =
            sums.each_ref().map(|sums| sums.get(block).map_or(0, |&sum| sum.into()));
        let is_power = count.is_power_of_two();
        let count = i64::from(count);
        let [u, v] = [u, v].map(|sum: i64| sum - count * i64::from(MIDDLE));
        let [red_v, green_u, green_v, blue_u] =
            [self.red_from_red, self.green_from_blue, self.green_from_red, self.blue_from_blue]
                .map(i64::from);
        let light = (light - count * i64::from(self.black)) * i64::from(self.brightness);
        let whole = count << PLACES;
        let colors = [v * red_v, u * green_u + v * green_v, u * blue_u];
        for (samples, color) in into.iter_mut().zip(colors) {
            let value = light + color + whole / 2;
            let value =
                if is_power { value >> whole.trailing_zeros() } else { value.div_euclid(whole) };
            if let Some(sample) = samples.get_mut(block) {
                *sample = u8::try_from(value.clamp(0, 255)).unwrap_or(0);
            }
        }
    }
}

impl Coding {
    /// `None` if it cannot be.
    pub(crate) fn factors(self) -> Option<Factors> {
        let Self { red, blue, is_full } = self;
        let green = 1.0 - red - blue;
        if !(red > 0.0 && blue > 0.0 && green > 0.05) {
            return None;
        }
        let (black, brightness, colors) =
            if is_full { (0, 1.0, 1.0) } else { (16, 255.0 / 219.0, 255.0 / 224.0) };
        let whole = |factor: f64| num::floor_i32(factor * f64::from(1 << PLACES) + 0.5);
        let color = |factor: f64| whole(factor * colors / f64::from(EIGHTHS));
        Some(Factors {
            black,
            brightness: whole(brightness),
            red_from_red: color(2.0 * (1.0 - red)),
            green_from_blue: color(-2.0 * blue * (1.0 - blue) / green),
            green_from_red: color(-2.0 * red * (1.0 - red) / green),
            blue_from_blue: color(2.0 * (1.0 - blue)),
        })
    }
}

/// A part of a row, as red, green and blue. The memory is used again for the next one.
#[derive(Debug, Default)]
pub(crate) struct Row {
    /// The differences of colour of the row in quarters, one sample for each that is in the file.
    quarters: Vec<i16>,
    /// The same in eighths for each pixel: blue, red.
    colors: [Vec<i16>; 2],
    /// Red, green, blue.
    pub(crate) samples: [Vec<u8>; 3],
}

impl Row {
    /// Fills it with some pixels of a row.
    pub(crate) fn read(
        &mut self,
        picture: &Picture,
        factors: &Factors,
        y: u32,
        Range { start: first, end }: Range<u32>,
    ) {
        let (across, _) = picture.layout().shared();
        let (near, far) = rows_of_color(picture.layout(), y);
        // The second of two pixels also needs the sample after its own.
        let samples = (first / across) as usize..(end.div_ceil(across) + 1) as usize;
        let skipped = first % across;
        for (which, colors) in self.colors.iter_mut().enumerate() {
            let [near, far] = [near, far].map(|y| picture.color(which, y).part(&samples));
            blend(&mut self.quarters, near, far);
            spread(colors, &self.quarters, across, skipped, skipped + (end - first));
        }
        let brightness = picture.brightness(y);
        let brightness = brightness.get(first as usize..end as usize).unwrap_or_default();
        self.mix(factors, brightness);
    }

    fn mix(&mut self, factors: &Factors, brightness: &[u8]) {
        let [red, green, blue] = &mut self.samples;
        for samples in [&mut *red, &mut *green, &mut *blue] {
            samples.clear();
            samples.resize(brightness.len(), 0);
        }
        let [from_blue, from_red] = &self.colors;
        let into = red.iter_mut().zip(green).zip(blue);
        let from = brightness.iter().zip(from_blue).zip(from_red);
        for (((red, green), blue), ((&light, &u), &v)) in into.zip(from) {
            let light = (i32::from(light) - factors.black) * factors.brightness;
            let (u, v) = (i32::from(u), i32::from(v));
            *red = sample(light + v * factors.red_from_red);
            *green = sample(light + u * factors.green_from_blue + v * factors.green_from_red);
            *blue = sample(light + u * factors.blue_from_blue);
        }
    }
}

/// The row of colour that has three quarters of what a row of pixels gets, and the one with the rest.
pub(crate) fn rows_of_color(layout: Layout, y: u32) -> (i64, i64) {
    if layout.shared().1 == 1 {
        return (y.into(), y.into());
    }
    // Two rows of pixels share a sample that lies in the middle between them. So it is a quarter of a
    // sample away from either.
    let own = i64::from(y / 2);
    (own, if y.is_multiple_of(2) { own - 1 } else { own + 1 })
}

/// Rounds to the nearest whole number from 0 to 255.
fn sample(value: i32) -> u8 {
    byte((value + (1 << (PLACES - 1))) >> PLACES)
}

/// What is outside of 0 to 255 is cut off.
#[expect(clippy::cast_sign_loss, reason = "nothing is negative any more")]
fn byte(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// Three quarters of the near row and one of the far one.
fn blend(into: &mut Vec<i16>, near: ColorRow<'_>, far: ColorRow<'_>) {
    into.clear();
    let mix = |(&near, &far): (&u8, &u8)| 3 * i16::from(near) + i16::from(far);
    if near.step == 1 {
        into.extend(near.samples.iter().zip(far.samples).map(mix));
    } else {
        let far = far.samples.iter().step_by(far.step);
        into.extend(near.samples.iter().step_by(near.step).zip(far).map(mix));
    }
}

/// Gives each pixel its colour. If two share a sample, it lies on the first of them, and the second
/// is halfway to the next one.
fn spread(into: &mut Vec<i16>, quarters: &[i16], across: u32, first: u32, end: u32) {
    into.clear();
    let (first, end) = (first as usize, end as usize);
    if across == 1 {
        let own = quarters.get(first..end).unwrap_or_default();
        into.extend(own.iter().map(|&sample| 2 * sample - MIDDLE));
        return;
    }
    into.resize(end - first, 0);
    let Some(&last) = quarters.last() else { return };
    let own = quarters.get(first / 2..).unwrap_or_default();
    // An odd first pixel is the second one of its pair.
    let (head, pairs) = into.split_at_mut((first % 2).min(end - first));
    let next = own.iter().skip(1).chain([&last]);
    let halfway = |(&own, &next): (&i16, &i16)| own + next - MIDDLE;
    if let Some(pixel) = head.first_mut() {
        *pixel = own.iter().zip(next).map(halfway).next().unwrap_or(0);
    }
    let own = own.get(head.len()..).unwrap_or_default();
    let (whole, half) = pairs.as_chunks_mut::<2>();
    let (inner, tail) = whole.split_at_mut(whole.len().min(own.len().saturating_sub(1)));
    for ([even, odd], pair) in inner.iter_mut().zip(own.windows(2)) {
        if let &[here, next] = pair {
            *even = 2 * here - MIDDLE;
            *odd = here + next - MIDDLE;
        }
    }
    for pixel in tail.as_flattened_mut() {
        *pixel = 2 * last - MIDDLE; // There is nothing behind the last one.
    }
    if let Some(pixel) = half.first_mut() {
        *pixel = 2 * own.get(inner.len() + tail.len()).copied().unwrap_or(last) - MIDDLE;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::picture::Layout;

    const HD: Coding = Coding { red: 0.2126, blue: 0.0722, is_full: false };

    /// The colour of a pixel by the definition in `docs/picture.md`, with numbers that round nowhere.
    /// What is outside of 0 to 255 is not cut off.
    pub(crate) fn defined(coding: Coding, picture: &Picture, x: u32, y: u32) -> [f64; 3] {
        let light = picture.brightness(y)[x as usize];
        let [blue, red] = [0, 1].map(|which| between(picture, which, x, y));
        let (black, light_range, color_range) =
            if coding.is_full { (0.0, 255.0, 255.0) } else { (16.0, 219.0, 224.0) };
        let light = (f64::from(light) - black) / light_range;
        let (blue, red) = ((blue - 128.0) / color_range, (red - 128.0) / color_range);
        let r = light + 2.0 * (1.0 - coding.red) * red;
        let b = light + 2.0 * (1.0 - coding.blue) * blue;
        let g = (light - coding.red * r - coding.blue * b) / (1.0 - coding.red - coding.blue);
        [r, g, b].map(|part| part * 255.0)
    }

    /// The colour difference at a pixel, sample by sample.
    fn between(picture: &Picture, which: usize, x: u32, y: u32) -> f64 {
        let (across, down) = picture.layout().shared();
        let (width, _) = picture.size();
        let at = |x: i64, y: i64| {
            let row = picture.color(which, y);
            let x = x.clamp(0, i64::from(width.div_ceil(across)) - 1);
            f64::from(row.samples[usize::try_from(x).unwrap() * row.step])
        };
        // Where the pixel is among the samples.
        let along = f64::from(x) / f64::from(across);
        let down = (f64::from(y) + 0.5) / f64::from(down) - 0.5;
        let (left, top) = (along.floor(), down.floor());
        let (right, below) = (along - left, down - top);
        let (left, top) = (num::floor_i32(left).into(), num::floor_i32(top).into());
        (at(left, top) * (1.0 - right) + at(left + 1, top) * right) * (1.0 - below)
            + (at(left, top + 1) * (1.0 - right) + at(left + 1, top + 1) * right) * below
    }

    #[test]
    fn colors_that_everybody_knows() {
        // The bars of a test card, as BT.709 writes them.
        for ([light, blue, red], expected) in [
            ([16, 128, 128], [0, 0, 0]),
            ([235, 128, 128], [255, 255, 255]),
            ([63, 102, 240], [255, 0, 0]),
            ([173, 42, 26], [0, 255, 0]),
            ([32, 240, 118], [0, 0, 255]),
        ] {
            let picture = Picture::new(Layout::I444, 1, 1, vec![light, blue, red]).unwrap();
            let mut row = Row::default();
            row.read(&picture, &HD.factors().unwrap(), 0, 0..1);
            for (samples, expected) in row.samples.iter().zip(expected) {
                assert!(samples[0].abs_diff(expected) <= 2, "{:?}, not {expected}", row.samples);
            }
        }
    }

    #[test]
    fn a_coding_that_cannot_be_is_refused() {
        for (red, blue) in [(0.0, 0.1), (0.6, 0.5), (0.5, 0.5), (f64::NAN, 0.1), (0.2, -0.1)] {
            assert!(Coding { red, blue, is_full: true }.factors().is_none(), "{red} {blue}");
        }
    }

    proptest! {
        #[test]
        fn every_pixel_is_as_it_is_defined(
            (width, height) in (1_u32..12, 1_u32..8),
            layout in prop::sample::select(vec![Layout::I420, Layout::Nv12, Layout::I422, Layout::I444]),
            is_full: bool,
            seed in prop::collection::vec(any::<u8>(), 300),
            cut in (0.0..1.0, 0.0..1.0),
        ) {
            let samples = seed[..layout.bytes(width, height)].to_vec();
            let picture = Picture::new(layout, width, height, samples).unwrap();
            let coding = Coding { is_full, ..HD };
            let first = num::ceil_u32(cut.0 * f64::from(width)) .min(width - 1);
            let end = (first + 1 + num::ceil_u32(cut.1 * f64::from(width))).min(width);
            let mut row = Row::default();
            for y in 0..height {
                row.read(&picture, &coding.factors().unwrap(), y, first..end);
                for x in first..end {
                    let expected = defined(coding, &picture, x, y);
                    for (samples, expected) in row.samples.iter().zip(expected) {
                        let expected = expected.clamp(0.0, 255.0);
                        prop_assert_eq!(samples.len(), (end - first) as usize);
                        let got = f64::from(samples[(x - first) as usize]);
                        prop_assert!((got - expected).abs() < 0.52, "{got}, not {expected} at {x}, {y}");
                    }
                }
            }
        }
    }
}
