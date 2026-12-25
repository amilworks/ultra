//! Draws a [`Frame`](lens_plan::frame::Frame) with the GPU.
//!
//! Everything has been decided before: the planner chose the levels, bricks and pieces.
//! This crate copies bricks into textures and evaluates each pixel as `docs/picture.md`
//! says. Its tests compare the result with `lens-cpu`.
//!
//! It uses only what `WebGL2` offers as well: textures, uniforms and fragment shaders.
//! One set of shaders then runs everywhere, and what is tested on one GPU is what runs on
//! the others.

#![warn(missing_docs)]

mod atlas;
mod canvas;
mod compiler;
mod device;
mod picture;
mod programs;
mod renderer;
#[cfg(test)]
mod testing;
mod texture;

pub use canvas::Target;
pub use compiler::{Compiler, Preparation};
pub use device::{Caps, Fault, Gpu, GpuError, Interface};
pub use picture::Reading;
pub use renderer::Renderer;
