//! Averages in which some samples have no value.

/// A weighted average, by the rule for missing samples in `docs/picture.md`.
///
/// Samples that do not exist are simply not added. If less than half of the weight has a
/// value, the average has none.
#[derive(Clone, Copy, Debug, Default)]
pub struct Average {
    sum: f64,
    /// Weight of the samples with a value.
    known: f64,
    /// Weight of all samples.
    total: f64,
}

impl Average {
    /// The part of the weight that needs a value. A little below one half, so that
    /// rounding does not decide the common case of exactly one half.
    pub const NEEDED: f64 = 0.499;

    /// Adds a sample, `None` if it has no value.
    pub fn add(&mut self, weight: f64, code: Option<f64>) {
        self.total += weight;
        if let Some(code) = code {
            self.sum += weight * code;
            self.known += weight;
        }
    }

    /// The average.
    #[must_use]
    pub fn finish(self) -> Option<f64> {
        (self.known > 0.0 && self.known >= self.total * Self::NEEDED).then(|| self.sum / self.known)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn average(samples: &[(f64, Option<f64>)]) -> Option<f64> {
        let mut average = Average::default();
        for &(weight, code) in samples {
            average.add(weight, code);
        }
        average.finish()
    }

    #[test]
    fn half_of_the_weight_needs_a_value() {
        assert_eq!(average(&[(0.5, Some(4.0)), (0.5, None)]), Some(4.0));
        assert_eq!(average(&[(0.4, Some(4.0)), (0.6, None)]), None);
        assert_eq!(average(&[(0.25, Some(4.0)), (0.75, Some(8.0))]), Some(7.0));
        assert_eq!(average(&[]), None);
    }
}
