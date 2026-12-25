//! Histograms.

use serde::{Deserialize, Serialize};

use crate::{num, tone::ValueScale};

/// Counts of numbers in equal bins between two edges.
///
/// Only samples with a value are counted, so the counts add up to the number of
/// valid samples.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Histogram {
    /// Lower edge of the first bin.
    pub low: f64,
    /// Upper edge of the last bin.
    pub high: f64,
    /// Samples per bin.
    pub counts: Vec<u64>,
}

impl Histogram {
    /// Counts `codes` in `bins` bins between the smallest and the largest value.
    ///
    /// Returns `None` when no value is finite. When all values are equal the edges
    /// are half a unit to either side.
    #[must_use]
    pub fn of(codes: impl Iterator<Item = f64> + Clone, bins: usize) -> Option<Self> {
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for code in codes.clone().filter(|code| code.is_finite()) {
            low = low.min(code);
            high = high.max(code);
        }
        if low > high {
            return None;
        }
        // A lone value sits in the middle of a range that contains it, however
        // large it is.
        if high <= low {
            let half = (low.abs() * 1e-9).max(0.5);
            low -= half;
            high += half;
        }
        Self::between(codes, low, high, bins)
    }

    /// Counts the codes from `low` to `high` in `bins` bins and leaves the others out.
    ///
    /// Returns `None` when there are no bins, or no room between the edges.
    #[must_use]
    pub fn between(
        codes: impl Iterator<Item = f64>,
        low: f64,
        high: f64,
        bins: usize,
    ) -> Option<Self> {
        if bins == 0 || low >= high || !(high - low).is_finite() {
            return None;
        }
        let mut histogram = Self { low, high, counts: vec![0; bins] };
        for code in codes.filter(|code| (low..=high).contains(code)) {
            let bin = histogram.bin(code);
            if let Some(count) = histogram.counts.get_mut(bin) {
                *count += 1;
            }
        }
        Some(histogram)
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "`as` saturates, and the result is limited to the last bin"
    )]
    fn bin(&self, code: f64) -> usize {
        let bins = self.counts.len();
        // The product of whole numbers is exact. So a code on an edge comes out as one.
        let position = (code - self.low) * num::count(bins as u64) / (self.high - self.low);
        (position.floor() as usize).min(bins.saturating_sub(1))
    }

    /// Samples counted.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.counts.iter().sum()
    }

    /// The same counts between physical values, the smaller one first. `None` if the edges
    /// have none.
    #[must_use]
    pub fn physical(mut self, scale: ValueScale) -> Option<Self> {
        (self.low, self.high) = (scale.physical(self.low)?, scale.physical(self.high)?);
        if self.low > self.high {
            (self.low, self.high) = (self.high, self.low);
            self.counts.reverse();
        }
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_that_are_not_numbers_are_not_counted() {
        // Contract C15.
        let codes = [f64::NAN, f64::NEG_INFINITY, 0.0, 5.0, 10.0, f64::INFINITY];
        let histogram = Histogram::of(codes.into_iter(), 10).unwrap();
        assert_eq!((histogram.low, histogram.high, histogram.total()), (0.0, 10.0, 3));
        assert_eq!(Histogram::of([f64::NAN].into_iter(), 4), None);
    }

    #[test]
    fn constant_data_has_one_filled_bin() {
        let histogram = Histogram::of([7.0; 9].into_iter(), 8).unwrap();
        assert_eq!((histogram.low, histogram.high, histogram.total()), (6.5, 7.5, 9));
        assert_eq!(histogram.counts[4], 9);
    }

    #[test]
    fn a_whole_number_on_an_edge_belongs_to_the_upper_bin() {
        for size in 1..=300_u32 {
            let codes = (0..=size).map(f64::from);
            for bins in [1, 2, 3, 7, 10, 49, 100, 128, 300] {
                let mut expected = vec![0; bins];
                for code in 0..=size as usize {
                    expected[(code * bins / size as usize).min(bins - 1)] += 1;
                }
                let histogram = Histogram::of(codes.clone(), bins).unwrap();
                assert_eq!(histogram.counts, expected, "0 to {size} in {bins} bins");
            }
        }
    }

    #[test]
    fn what_lies_outside_the_edges_is_not_counted() {
        let codes = [-0.1, 0.0, 0.9, 1.0, 2.0, 2.1, f64::NAN];
        let histogram = |low, high, bins| Histogram::between(codes.into_iter(), low, high, bins);
        assert_eq!(histogram(0.0, 2.0, 2).unwrap().counts, [2, 2]);
        assert_eq!(histogram(3.0, 5.0, 2).unwrap().counts, [0, 0]);
        assert_eq!((histogram(2.0, 2.0, 2), histogram(0.0, 1.0, 0)), (None, None));
        assert_eq!((histogram(f64::NAN, 1.0, 2), histogram(f64::MIN, f64::MAX, 2)), (None, None));
    }

    #[test]
    fn physical_values_rise_from_left_to_right() {
        let counted = Histogram { low: 0.0, high: 4.0, counts: vec![1, 2] };
        let physical = |slope| counted.clone().physical(ValueScale::new(slope, 10.0).unwrap());
        let expected = |low, high, counts| Some(Histogram { low, high, counts });
        assert_eq!(physical(0.5), expected(10.0, 12.0, vec![1, 2]));
        assert_eq!(physical(-0.5), expected(8.0, 10.0, vec![2, 1]));
    }

    #[test]
    fn the_largest_value_lands_in_the_last_bin() {
        let histogram = Histogram::of([0.0, 1.0, 2.0, 3.0, 4.0].into_iter(), 4).unwrap();
        assert_eq!(histogram.counts, [1, 1, 1, 2]);
    }
}
