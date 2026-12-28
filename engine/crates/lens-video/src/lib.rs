//! Makes the chunks of a video.
//!
//! The server presents a video as an array whose chunks it does not have (`docs/wire.md`, "Videos").
//! It has the file, and a list of the pictures in it. The browser has a decoder. This crate stands
//! between the two: a [`VideoReader`] is asked for chunks, says which parts of the file it needs and
//! what the decoder has to do, is given the decoded pictures, and answers. `lens-data` asks for the
//! chunks as it does for any others, and never learns where they come from.
//!
//! This crate performs no I/O, and it does not decode. The list and the pictures come from strangers:
//! sizes are compared with limits before memory is reserved.

#![warn(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

mod blocks;
mod color;
mod cut;
mod film;
mod parts;
mod picture;
mod reader;

pub use color::Coding;
pub use cut::{Cutter, Place};
pub use film::{Facts, Film, FilmError, Frame, Level};
pub use picture::{Layout, Picture};
pub use reader::{Event, Part, VideoReader};
