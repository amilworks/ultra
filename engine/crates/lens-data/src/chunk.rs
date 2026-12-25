//! The bytes of a chunk, as they were stored and as they are used.

use std::{
    ops::{Deref, Range},
    rc::Rc,
};

use lens_core::{Axis, SourceInfo};

use crate::{
    grid::{ChunkId, Grid, Region},
    samples::Place,
    zarr::DataType,
};

/// A part of a buffer. Chunks that were fetched together share one.
#[derive(Clone, Debug)]
pub(crate) struct Bytes {
    buffer: Rc<Vec<u8>>,
    range: Range<usize>,
}

impl Bytes {
    pub(crate) fn new(buffer: Vec<u8>) -> Self {
        Self { range: 0..buffer.len(), buffer: Rc::new(buffer) }
    }

    /// Another part of the same buffer. What lies outside it is left out.
    pub(crate) fn part(&self, range: Range<usize>) -> Self {
        let end = range.end.min(self.buffer.len());
        Self { buffer: self.buffer.clone(), range: range.start.min(end)..end }
    }

    /// Whether these are not only equal bytes, but the same ones.
    pub(crate) fn is(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.buffer, &other.buffer) && self.range == other.range
    }

    /// The same bytes in a buffer that holds nothing else. To be kept, so that the bytes
    /// around them can go.
    pub(crate) fn alone(&self) -> Self {
        if self.len() == self.buffer.len() { self.clone() } else { Self::new(self.to_vec()) }
    }
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.buffer.get(self.range.clone()).unwrap_or_default()
    }
}

/// A chunk that has arrived, in the form in which it was stored.
#[derive(Clone, Debug)]
pub(crate) struct Stored {
    pub(crate) bytes: Bytes,
    /// `None` if they stand for the samples of the chunk and nothing else.
    pub(crate) within: Option<Within>,
    /// The object it comes from, for messages.
    pub(crate) path: Rc<str>,
}

/// Where a piece of a container is in the blocks that hold it.
#[derive(Clone, Debug)]
pub(crate) struct Within {
    /// Plain bytes in all of these blocks.
    pub(crate) size: usize,
    /// Those that belong to the piece.
    pub(crate) place: Range<usize>,
}

/// A chunk that can be used.
#[derive(Clone, Debug)]
pub(crate) enum Chunk {
    /// Its samples, little-endian, in the order that the metadata gives.
    Samples(Bytes),
    /// Nothing was stored. Every sample has the fill value.
    Fill,
}

/// The samples of a chunk, and what has to be known to find one of them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Samples<'a> {
    pub(crate) info: &'a SourceInfo,
    pub(crate) grid: &'a Grid,
    pub(crate) chunk: ChunkId,
    pub(crate) data_type: DataType,
    /// All samples, or the one that stands for all of them.
    pub(crate) bytes: &'a [u8],
    pub(crate) is_fill: bool,
}

impl Samples<'_> {
    /// Where a part of the chunk is in the bytes.
    pub(crate) fn place(&self, part: &Region, axes: [Axis; 3]) -> Place {
        if self.is_fill {
            return Place { first: 0, steps: [0; 3] };
        }
        let steps = axes.map(|axis| self.grid.stride(axis));
        Place { first: self.grid.offset(self.chunk, part), steps }
    }
}
