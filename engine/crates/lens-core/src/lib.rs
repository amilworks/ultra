//! Numbers, geometry and view state shared by every part of the Lens engine.
//!
//! This crate is the engine's definition of *correct*. It has no I/O, no clock,
//! no GPU and no browser in it, so every rule here can be tested directly.
//!
//! # Conventions
//!
//! * Vectors are ordered **x, y, z**. In memory x varies fastest.
//! * An **index** coordinate is a sample position: the integer `i` is the centre
//!   of sample `i`, which covers `[i - 0.5, i + 0.5)`. NIfTI, DICOM and
//!   OME-Zarr 0.6 agree on this.
//! * **Base index** means the index coordinate of level 0, the full resolution.
//!   Every level states how its own indices map to it ([`LevelGeometry`]).
//! * A **code** is the stored number. A **physical** value is
//!   `slope * code + intercept`. Windows are given in physical units and applied
//!   to codes ([`tone`]).
//! * Geometry is `f64`. Narrowing to `f32` happens where data goes to the GPU.

#![warn(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

pub mod average;
pub mod brick;
pub mod camera;
pub mod cells;
pub mod color;
pub mod failure;
pub mod geometry;
pub mod histogram;
pub mod names;
pub mod num;
pub mod picture;
pub mod pyramid;
pub mod scale_bar;
pub mod source;
pub mod tone;
pub mod view;
pub mod voxel;

pub use brick::{BlockKey, BlockRequest, BlockShape, BrickKey, BrickShape, BrickStats};
pub use failure::Failure;
pub use geometry::{
    Anatomy, Axis, Convention, Direction, Layout, LevelGeometry, Space, SpaceFrame,
};
pub use source::{ChannelInfo, Level, Reduction, Semantics, SourceError, SourceInfo};
pub use tone::{CodeWindow, Tone, ValueScale, Window};
pub use voxel::VoxelType;

pub use glam;
