//! The renderer for a browser worker: types in, types out, no logic.
//!
//! Its host is `frontend/src/lens/engine/render.worker.ts`. Descriptions travel as JSON,
//! samples as typed arrays. The JSON types are listed in
//! `frontend/src/lens/engine/protocol.ts`; `tests/protocol.rs` compares the two.

#![warn(missing_docs)]

#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
mod compiler;
mod message;
#[cfg(target_arch = "wasm32")]
mod renderer;

pub use message::{GpuDescription, JobMessage, TickMessage, Trouble};
#[cfg(target_arch = "wasm32")]
pub use renderer::LensRenderer;
