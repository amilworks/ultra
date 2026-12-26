//! The program `lens`: says what an OME-Zarr folder holds, and draws it as a PNG.
//!
//! It is for tests, benchmarks and pictures that are made on a server. Like a browser it is a
//! host of `lens-engine`, with a folder instead of a server and threads instead of workers.
//!
//! ```text
//! arguments ──► document ──► settings ──► host or reference ──► render
//!                  │                          │
//!                folder ◄──────────────── readers
//! ```

mod arguments;
mod console;
mod document;
mod folder;
mod host;
mod info;
mod plate;
mod readers;
mod reference;
mod render;
mod settings;

use std::{
    panic,
    process::{self, ExitCode},
};

use arguments::Task;

fn main() -> ExitCode {
    // A thread that ends like this would leave the others waiting for it.
    panic::set_hook(Box::new(|mistake| {
        let what = mistake.payload_as_str().unwrap_or("it panicked");
        let place = mistake.location().map(ToString::to_string).unwrap_or_default();
        console::say(&format!("this program has a mistake: {what} ({place})"));
        process::exit(1);
    }));
    let done = match arguments::read() {
        Task::Info(options) => info::show(&options),
        Task::Render(options) => render::render(&options),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            console::say(&format!("{error:#}"));
            ExitCode::FAILURE
        }
    }
}
