//! The reader for a browser worker: types in, types out, no logic.
//!
//! Its host is `frontend/src/lens/engine/data.worker.ts`. The host fetches; this module
//! says what to fetch and turns the bytes into bricks.

#![warn(missing_docs)]

mod message;
#[cfg(target_arch = "wasm32")]
mod reader;

pub use message::{EventMessage, Opened, Units};
#[cfg(target_arch = "wasm32")]
pub use reader::{BlockMessage, LensReader};
