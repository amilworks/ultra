//! What is fetched from the store, and what comes back.

use std::{cmp::Ordering, ops::Range, rc::Rc};

use lens_core::Failure;

use crate::{
    goal::ReadError,
    grid::{ChunkId, ObjectId},
};

/// Names one fetch. Numbers are never used twice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FetchId(pub u64);

/// Bytes to fetch from the store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fetch {
    /// To be named in [`Reader::fetched`](crate::Reader::fetched).
    pub id: FetchId,
    /// Path of the object in the store.
    pub path: String,
    /// Which part of it, or all of it.
    pub range: Option<ByteRange>,
    /// A longer answer is an error and need not be read to its end.
    pub limit: u64,
    /// The samples that its chunks have inside the picture. What lies outside hardly takes any
    /// room in a file, and the index of a shard has none.
    pub samples: u64,
    /// Whether no cache may answer: what has come from there before was no good.
    pub is_fresh: bool,
}

/// A part of an object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteRange {
    /// The first bytes: this many, or all if there are fewer.
    First {
        /// The largest number of bytes.
        most: u64,
    },
    /// `length` bytes from `offset` on.
    From {
        /// The first byte.
        offset: u64,
        /// Number of bytes.
        length: u64,
    },
    /// The last `length` bytes.
    Last {
        /// Number of bytes.
        length: u64,
    },
}

/// What became of a fetch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fetched {
    /// The bytes that were asked for.
    Bytes(Vec<u8>),
    /// The store has no such object.
    Absent,
    /// Something went wrong.
    Failed(Failure),
}

/// What a fetch is for.
#[derive(Debug)]
pub(crate) enum Purpose {
    /// Where the chunks of an object are.
    Index(ObjectId),
    /// All pieces of a container.
    Container(ObjectId),
    /// Chunks, or parts of them.
    Parts(Vec<Part>),
}

/// What a fetch brings of a chunk.
#[derive(Clone, Debug)]
pub(crate) struct Part {
    pub(crate) chunk: ChunkId,
    /// A piece of a container has a part for each block that it needs, others have one.
    pub(crate) number: usize,
    /// Where it is in the answer. `None` is all of it.
    pub(crate) place: Option<Range<usize>>,
}

/// A fetch that is waiting for its turn or for its answer.
#[derive(Debug)]
pub(crate) struct Pending {
    pub(crate) purpose: Purpose,
    pub(crate) path: Rc<str>,
    /// The largest size of the answer,
    pub(crate) limit: u64,
    /// and whether it is the only one. Then something says that the object is that long.
    pub(crate) is_exact: bool,
    /// Decoded size of what it brings,
    pub(crate) bytes: u64,
    /// and how much of it is there.
    pub(crate) arrived: u64,
    /// What had arrived for the reader when it began.
    pub(crate) before: u64,
}

impl Pending {
    /// Checks an answer. `None` means that there is nothing, which is a valid answer as
    /// long as nothing says that there should be something.
    pub(crate) fn accept(&self, result: Fetched) -> Result<Option<Vec<u8>>, ReadError> {
        let lost = |failure| Err(ReadError::Load { path: self.path.to_string(), failure });
        match result {
            Fetched::Absent if self.is_exact && matches!(self.purpose, Purpose::Parts(_)) => {
                lost(Failure::Damaged)
            }
            Fetched::Absent => Ok(None),
            Fetched::Failed(failure) => lost(failure),
            Fetched::Bytes(bytes) => match (bytes.len() as u64).cmp(&self.limit) {
                Ordering::Equal => Ok(Some(bytes)),
                Ordering::Greater => lost(Failure::Damaged),
                // A connection that ended early.
                Ordering::Less if self.is_exact => lost(Failure::Server),
                Ordering::Less => Ok(Some(bytes)),
            },
        }
    }
}

/// Neighbouring parts of an object that one fetch brings.
#[derive(Debug)]
pub(crate) struct Run {
    pub(crate) bytes: Range<u64>,
    /// What each part is, and where it is in the object.
    pub(crate) members: Vec<(Part, Range<u64>)>,
}

impl Run {
    /// Puts parts together that are at most `gap` bytes apart, up to `most` bytes.
    ///
    /// All of them arrive at the end, so they should be equally urgent.
    pub(crate) fn join(mut parts: Vec<(Part, Range<u64>)>, gap: u64, most: u64) -> Vec<Self> {
        parts.sort_by_key(|(_, range)| range.start);
        let mut runs: Vec<Self> = Vec::new();
        for (part, range) in parts {
            match runs.last_mut() {
                Some(run) if run.can_take(&range, gap, most) => {
                    run.bytes.end = run.bytes.end.max(range.end);
                    run.members.push((part, range));
                }
                _ => runs.push(Self { bytes: range.clone(), members: vec![(part, range)] }),
            }
        }
        runs
    }

    /// What to ask for, and what it brings.
    pub(crate) fn into_request(self) -> (ByteRange, u64, Purpose) {
        let Self { bytes: Range { start, end }, members } = self;
        let at = |byte: u64| usize::try_from(byte - start).unwrap_or(usize::MAX);
        let parts = members.into_iter().map(|(part, range)| {
            let place = Some(at(range.start)..at(range.end));
            Part { place, ..part }
        });
        let length = end - start;
        (ByteRange::From { offset: start, length }, length, Purpose::Parts(parts.collect()))
    }

    /// Whether it is better to fetch another range along than to fetch it alone.
    fn can_take(&self, range: &Range<u64>, gap: u64, most: u64) -> bool {
        range.start <= self.bytes.end.saturating_add(gap)
            && range.end.max(self.bytes.end) - self.bytes.start <= most
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nothing in a file says that the places of its chunks do not overlap.
    #[test]
    fn a_run_holds_all_of_its_parts() {
        let part =
            |number| Part { chunk: ChunkId { level: 0, index: [0; 5] }, number, place: None };
        let parts = vec![(part(1), 10..20), (part(0), 0..100)];
        let [run] = Run::join(parts, 0, 1000).try_into().unwrap();
        let (range, length, purpose) = run.into_request();
        assert_eq!((range, length), (ByteRange::From { offset: 0, length: 100 }, 100));
        let Purpose::Parts(parts) = purpose else { panic!("{purpose:?}") };
        let places: Vec<_> = parts.into_iter().map(|part| part.place).collect();
        assert_eq!(places, [Some(0..100), Some(10..20)]);
    }
}
