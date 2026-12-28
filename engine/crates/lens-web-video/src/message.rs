//! What the reader tells its host.

use lens_core::Failure;
use lens_video::{Event, Part};
use serde::Serialize;

/// What to do next.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", rename_all_fields = "camelCase", tag = "kind")]
pub enum StepMessage {
    /// Fetch this and report back.
    Fetch {
        /// The number of the part of the file, or `null` for the list of the pictures.
        part: Option<u32>,
        /// A longer answer is an error and need not be read to its end.
        limit: u32,
        /// Whether the server itself has to answer, and no cache.
        is_fresh: bool,
    },
    /// This fetch is not needed any more. Do not report back.
    Abort {
        /// As in `fetch`.
        part: Option<u32>,
    },
    /// Begin anew with the decoder.
    Start {
        /// Whether the hardware has not managed it.
        is_in_software: bool,
    },
    /// Decode a picture. Call `takeBytes`.
    Decode {
        /// What comes out has this name.
        stamp: u32,
        /// Whether a decoder can begin with it.
        is_key: bool,
    },
    /// Give away everything that is in the decoder.
    Finish,
    /// A chunk is ready. Call `takeBytes`.
    Chunk {
        /// The number of the request.
        id: u32,
    },
    /// A chunk will not come.
    Failed {
        /// The number of the request.
        id: u32,
        /// Why.
        failure: Failure,
    },
    /// Nothing to do until something is asked or arrives.
    Idle,
}

const fn number(part: Part) -> Option<u32> {
    match part {
        Part::Index => None,
        Part::File(number) => Some(number),
    }
}

impl StepMessage {
    /// Translates what the reader says. Bytes are returned next to the message, because they do not
    /// travel as text.
    #[must_use]
    pub fn new(event: Event) -> (Self, Option<Vec<u8>>) {
        let message = match event {
            Event::Fetch { part, limit, is_fresh } => {
                Self::Fetch { part: number(part), limit, is_fresh }
            }
            Event::Abort(part) => Self::Abort { part: number(part) },
            Event::Start { is_in_software } => Self::Start { is_in_software },
            Event::Decode { stamp, is_key, coded } => {
                return (Self::Decode { stamp, is_key }, Some(coded));
            }
            Event::Finish => Self::Finish,
            Event::Chunk { id, samples } => return (Self::Chunk { id }, Some(samples)),
            Event::Failed { id, failure } => Self::Failed { id, failure },
            Event::Idle => Self::Idle,
        };
        (message, None)
    }
}
