//! The engine as a host uses it.
//!
//! A host is a browser worker or a command-line program. It gives the engine a source, a
//! view and a GPU, carries out the requests that the engine starts, hands over the blocks
//! that arrive, and calls [`Engine::tick`] once per screen refresh for as long as the
//! engine asks for it.
//!
//! ```text
//! open, set_view, set_stage, gesture       what the person wants
//!          │
//!          ▼
//!        tick ──► start, cancel            requests for the data workers
//!          │  ──► report                   what is on screen, for the interface
//!          │  ──► show?                    then call `show` with the canvas
//!          ▼
//! sent, block_arrived, block_failed        answers of the data workers
//! ```

#![warn(missing_docs)]

mod ahead;
mod engine;
mod machine;
mod stopwatch;

pub use engine::{BlockData, Clock, Engine, Tick};
pub use lens_core::Failure;
pub use lens_gpu::{Caps, Compiler, Fault, Gpu, GpuError, Interface, Reading, Renderer, Target};
pub use lens_plan::{
    ChannelReport, DetailReport, Job, JobId, Limits, LoadLimits, Moment, PlaneReport, Report,
    Saving, State, ViewportReport,
};
pub use machine::Machine;
