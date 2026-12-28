//! The reader of videos for a browser worker: types in, types out, no logic.
//!
//! Its host is `frontend/src/lens/engine/film.ts`. The host fetches and has the decoder of the browser;
//! this module says what to fetch and to decode, and turns decoded pictures into chunks.

#![warn(missing_docs)]

mod message;
#[cfg(target_arch = "wasm32")]
mod reader;

pub use message::StepMessage;
#[cfg(target_arch = "wasm32")]
pub use reader::LensVideo;
