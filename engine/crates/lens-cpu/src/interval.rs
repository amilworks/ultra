//! "Positions" and "Edges" in `docs/picture.md`.

use lens_core::num;

/// The piece `[low, high)` of an axis.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Interval {
    pub(crate) low: f64,
    pub(crate) high: f64,
}

impl Interval {
    /// The piece of this length around a position.
    pub(crate) fn around(center: f64, length: f64) -> Self {
        Self { low: center - length / 2.0, high: center + length / 2.0 }
    }

    /// What one sample covers.
    pub(crate) fn of_sample(index: i32) -> Self {
        Self::around(f64::from(index), 1.0)
    }

    /// What a row of samples covers.
    pub(crate) fn of_row(samples: u32) -> Self {
        Self { low: -0.5, high: f64::from(samples) - 0.5 }
    }

    /// The piece between the places that the two ends are carried to.
    pub(crate) fn map(self, place: impl Fn(f64) -> f64) -> Self {
        Self { low: place(self.low), high: place(self.high) }
    }

    /// Whether a position is inside. One on an edge belongs to the upper side, and rounding
    /// does not decide.
    pub(crate) fn holds(self, position: f64) -> bool {
        (self.low..self.high).contains(&(position + num::EDGE))
    }

    /// The part that lies in the other one.
    pub(crate) fn cut_to(self, other: Self) -> Self {
        Self { low: self.low.max(other.low), high: self.high.min(other.high) }
    }

    /// The length of the part that both have. Not above 0 if they have none.
    pub(crate) fn overlap(self, other: Self) -> f64 {
        let common = self.cut_to(other);
        common.high - common.low
    }
}
