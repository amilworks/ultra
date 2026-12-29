//! Reads OME-Zarr: metadata, shards and codecs.
//!
//! This crate performs no I/O. [`Dataset::open`] understands the document that describes a
//! file (`docs/wire.md`). A [`Reader`] is asked for blocks of bricks, says which bytes it
//! needs, is given them, and answers. Whoever drives it decides how bytes are fetched.
//!
//! Files come from strangers. Sizes in them are compared with limits before memory is
//! reserved, and damaged data ends in an error that names the object.

#![warn(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

mod block;
mod cache;
mod chunk;
mod codec;
mod container;
mod contrast;
mod dataset;
pub mod document;
mod fetch;
mod goal;
mod grid;
pub mod json;
mod kept;
mod labels;
mod look;
mod ngff;
mod otsu;
mod probe;
mod reader;
mod samples;
mod zarr;

pub use block::Block;
pub use codec::DecodeError;
pub use contrast::{Contrast, Extent, InSight};
pub use dataset::{Dataset, OpenError};
pub use document::Document;
pub use fetch::{ByteRange, Fetch, FetchId, Fetched};
pub use goal::{Answer, ReadError};
pub use otsu::Otsu;
pub use probe::Value;
pub use reader::{Event, Progress, Reader, ReaderLimits};
pub use zarr::ArrayError;
