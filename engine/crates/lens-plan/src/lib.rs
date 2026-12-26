//! Decides what to load, what to keep and what to draw.
//!
//! No I/O, no clock and no GPU. Time and the results of loading are arguments, so
//! every decision can be tested and repeated.

#![warn(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

mod atlas;
mod blocks;
mod cameras;
pub mod fixed;
pub mod frame;
mod loading;
mod lost;
mod moments;
mod on_screen;
mod overlay;
pub mod pacing;
mod planner;
mod quick;
mod report;
mod scene;
mod sight;
#[cfg(test)]
mod testing;

pub use lens_core::Failure;
pub use loading::{Job, JobId, LoadLimits};
pub use moments::Moment;
pub use planner::{Limits, Plan, Planner};
pub use report::{ChannelReport, DetailReport, PlaneReport, Report, Saving, State, ViewportReport};
