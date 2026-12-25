//! Synthetic data sets and picture comparison for tests and benchmarks.
//!
//! Not part of the product: other crates may use it as a dev-dependency only.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a broken test fixture should stop the test at once"
)]

mod cases;
mod compare;
mod dice;
mod phantom;
mod scene;
mod store;

pub use cases::{Case, cases};
pub use compare::{Difference, Tolerance, assert_matches, difference, save};
pub use dice::Dice;
pub use phantom::{At, Coarser, Phantom, Recipe};
pub use scene::{BACKGROUND, BETWEEN, PENDING, extent, stage, view, viewport};
