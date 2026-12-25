//! What the host is told.

use lens_engine::{Caps, Fault, Interface, Job, JobId, Report, Tick};
use serde::Serialize;

/// What the GPU is, for the host and for bug reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuDescription<'a> {
    /// `webgpu`, `webgl` or `native`.
    pub interface: &'static str,
    /// Whether a program imitates the GPU.
    pub software: bool,
    /// Its name. Often empty.
    pub name: &'a str,
    /// The longest edge of a canvas.
    pub texture_edge: u32,
}

impl<'a> GpuDescription<'a> {
    /// Describes a GPU.
    #[must_use]
    pub fn new(caps: &'a Caps) -> Self {
        Self {
            interface: match caps.interface {
                Interface::WebGpu => "webgpu",
                Interface::WebGl => "webgl",
                Interface::Native => "native",
            },
            software: caps.software,
            name: &caps.name,
            texture_edge: caps.texture_edge,
        }
    }
}

/// The result of a tick.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TickMessage {
    /// Requests for the data workers, the most urgent first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub start: Vec<JobMessage>,
    /// Requests that are not wanted any more.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cancel: Vec<u32>,
    /// What is on screen, if that has changed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report: Option<Report>,
    /// When to call `tick` again, on the clock of `performance.now()`. A time that has
    /// passed means: at the next refresh. Without it there is nothing to do.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wake: Option<f64>,
    /// Something is wrong with the GPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trouble: Option<Trouble>,
}

/// A request for a data worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct JobMessage {
    /// To be named in the answer.
    pub id: u32,
    /// Requests with the same number are best given to the same worker.
    pub affinity: u32,
    /// How urgent it is, from 0 down. For `LensReader.read`.
    pub rank: u8,
    /// For `LensReader.read`. The host does not need to look into it.
    pub request: String,
}

/// Something is wrong with the GPU.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase", tag = "kind", content = "message")]
pub enum Trouble {
    /// The device is gone. Only a new renderer helps.
    Lost(String),
    /// There is not enough memory. A new renderer that uses less may do better.
    Memory(String),
    /// A command failed. The picture may be wrong.
    Fault(String),
}

impl From<Fault> for Trouble {
    fn from(Fault { is_out_of_memory, message }: Fault) -> Self {
        if is_out_of_memory { Self::Memory(message) } else { Self::Fault(message) }
    }
}

/// Numbers of requests are never used twice, and nobody makes four billion of them.
pub(crate) fn short(id: JobId) -> u32 {
    u32::try_from(id.0).unwrap_or(u32::MAX)
}

impl TickMessage {
    /// Translates what the engine says.
    #[must_use]
    pub fn new(tick: Tick, trouble: Option<Trouble>) -> Self {
        let job = |job: Job| JobMessage {
            id: short(job.id),
            affinity: (job.affinity >> 32) as u32,
            rank: job.rank,
            request: serde_json::to_string(&job.request).unwrap_or_default(),
        };
        Self {
            start: tick.start.into_iter().map(job).collect(),
            cancel: tick.cancel.into_iter().map(short).collect(),
            report: tick.report,
            wake: tick.wake,
            trouble,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quiet_tick_says_next_to_nothing() {
        let message = TickMessage::new(Tick { wake: Some(12.5), ..Tick::default() }, None);
        assert_eq!(serde_json::to_string(&message).unwrap(), r#"{"wake":12.5}"#);
    }

    #[test]
    fn trouble_has_a_kind_and_a_message() {
        let fault = |is_out_of_memory| Fault { is_out_of_memory, message: "no".to_owned() };
        for (trouble, expected) in [
            (Trouble::Lost("gone".to_owned()), r#"{"kind":"lost","message":"gone"}"#),
            (fault(true).into(), r#"{"kind":"memory","message":"no"}"#),
            (fault(false).into(), r#"{"kind":"fault","message":"no"}"#),
        ] {
            assert_eq!(serde_json::to_string(&trouble).unwrap(), expected);
        }
    }
}
