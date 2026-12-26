//! What a request wants, and how it gets there chunk by chunk.

use std::collections::BTreeSet;

use lens_core::{Failure, SourceInfo, Window, histogram::Histogram, num, tone::ValueScale};

use crate::{
    block::{Block, Builder},
    chunk::Samples,
    codec::DecodeError,
    contrast::{Contrast, Survey},
    grid::{ChunkId, Grid, Region},
    look::Look,
    otsu::{Comparison, Otsu},
    probe::{Probe, Value},
};

/// An answer to a request.
#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    /// To [`Reader::read`](crate::Reader::read).
    Block(Block),
    /// To [`Reader::probe`](crate::Reader::probe): one value per channel.
    Values(Vec<Value>),
    /// To [`Reader::measure`](crate::Reader::measure).
    Histogram(Option<Histogram>),
    /// To [`Reader::contrast`](crate::Reader::contrast).
    Contrast(Option<Contrast>),
    /// To [`Reader::otsu`](crate::Reader::otsu).
    Otsu(Option<Otsu>),
}

/// Why a request has no answer.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ReadError {
    /// The bytes did not arrive.
    #[error("{path} could not be loaded")]
    Load {
        /// The object.
        path: String,
        /// The reason.
        failure: Failure,
    },
    /// The bytes make no sense.
    #[error("{path}: {error}")]
    Decode {
        /// The object.
        path: String,
        /// What is wrong.
        error: DecodeError,
    },
    /// The request names something that does not exist.
    #[error("the request is outside the data")]
    Outside,
}

impl ReadError {
    /// What it means for whoever asked.
    #[must_use]
    pub const fn failure(&self) -> Failure {
        match self {
            Self::Load { failure, .. } => *failure,
            // Worth another attempt.
            Self::Decode { error: DecodeError::Memory, .. } => Failure::Server,
            Self::Decode { .. } | Self::Outside => Failure::Damaged,
        }
    }
}

/// A histogram that is asked for.
#[derive(Debug)]
pub(crate) struct Distribution {
    pub(crate) channel: u32,
    pub(crate) look: Look,
    pub(crate) bins: usize,
    /// Physical values. `None` stands for all that are found.
    pub(crate) range: Option<Window>,
}

impl Distribution {
    fn finish(self, info: &SourceInfo) -> Option<Histogram> {
        let scale = info.channels.get(self.channel as usize)?.scale;
        // If values fall while codes rise, the codes are turned round, so that the upper one
        // of two bins has the larger values.
        let turn = scale.slope().signum();
        let scale = ValueScale::new(scale.slope() * turn, scale.intercept()).ok()?;
        let codes = self.look.codes().flatten().map(|code| code * turn);
        let counted = match self.range {
            None => Histogram::of(codes, self.bins),
            Some(Window { low, high }) => {
                Histogram::between(codes, code_of(scale, low), code_of(scale, high), self.bins)
            }
        };
        counted?.physical(scale)
    }
}

/// The code of a value. From a code to its value and back, a digit may be lost. Then the
/// samples with the largest value would lie outside their own range.
fn code_of(scale: ValueScale, value: f64) -> f64 {
    let code = scale.code(value);
    let mut stored = [code.round(), num::narrow(code).into()].into_iter();
    stored.find(|&code| scale.physical(code) == Some(value)).unwrap_or(code)
}

#[derive(Debug)]
pub(crate) enum Goal {
    Block(Builder),
    Values(Probe),
    Histogram(Distribution),
    Contrast(Survey),
    Otsu(Comparison),
}

impl Goal {
    /// Whether this only looks at samples here and there.
    pub(crate) fn is_look(&self) -> bool {
        matches!(self, Self::Histogram(_) | Self::Contrast(_) | Self::Otsu(_))
    }

    /// Takes from a chunk what it needs.
    pub(crate) fn add(&mut self, chunk: &Samples<'_>) {
        match self {
            Self::Block(builder) => {
                let fits = builder.add(chunk);
                debug_assert!(fits, "the size was checked when the chunk was decoded");
            }
            Self::Values(probe) => probe.add(chunk),
            Self::Histogram(distribution) => distribution.look.add(chunk),
            Self::Contrast(survey) => survey.look().add(chunk),
            Self::Otsu(comparison) => comparison.add(chunk),
        }
    }

    /// Whether every sample of a chunk goes into a block, so that the chunk will not be
    /// needed again soon.
    pub(crate) fn uses_up(&self, extent: &Region) -> bool {
        match self {
            Self::Block(builder) => builder.region().intersect(extent) == *extent,
            Self::Values(_) | Self::Histogram(_) | Self::Contrast(_) | Self::Otsu(_) => false,
        }
    }

    /// Once all chunks are there: which ones it turns out to need besides.
    pub(crate) fn go_on(&mut self, info: &SourceInfo, grids: &[Grid]) -> Option<BTreeSet<ChunkId>> {
        match self {
            Self::Contrast(survey) => survey.go_on(info, grids),
            Self::Block(_) | Self::Values(_) | Self::Histogram(_) | Self::Otsu(_) => None,
        }
    }

    pub(crate) fn finish(self, info: &SourceInfo) -> Answer {
        match self {
            Self::Block(builder) => Answer::Block(builder.finish()),
            Self::Values(probe) => Answer::Values(probe.finish()),
            Self::Histogram(distribution) => Answer::Histogram(distribution.finish(info)),
            Self::Contrast(survey) => Answer::Contrast(survey.finish(info)),
            Self::Otsu(comparison) => Answer::Otsu(comparison.finish()),
        }
    }
}
