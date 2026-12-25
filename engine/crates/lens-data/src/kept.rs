//! Chunks that may be needed again.

use crate::{
    cache::Cache,
    chunk::{Bytes, Chunk, Stored},
    grid::ChunkId,
};

/// Keeps chunks that have been used, some as they were stored and some ready to be used.
///
/// A slice needs a whole layer of chunks. If chunks are many slices deep, the next slices
/// need the same layer again, and decoded it is often larger than all the memory for it.
/// To fetch a chunk again takes at least ten times as long as to decode it again. Most of
/// the memory therefore holds chunks in their compressed form, where several times as many
/// have room, and the rest holds decoded ones. `reader/tests/scrolling.rs` counts what
/// that leaves to do.
#[derive(Debug)]
pub(crate) struct Kept {
    stored: Cache<ChunkId, Stored>,
    ready: Cache<ChunkId, Chunk>,
    /// For both together.
    limit: usize,
}

impl Kept {
    /// What a chunk takes besides its samples. A buffer has a head and is counted.
    const READY: usize = Cache::<ChunkId, Chunk>::ENTRY + Self::BUFFER;
    /// What a chunk takes besides its bytes and its path.
    const STORED: usize = Cache::<ChunkId, Stored>::ENTRY + 2 * Self::BUFFER;
    const BUFFER: usize = size_of::<Vec<u8>>() + 2 * size_of::<usize>();

    pub(crate) const fn new(limit: usize) -> Self {
        Self { stored: Cache::new(limit / 4 * 3), ready: Cache::new(limit), limit }
    }

    /// A chunk that can be used at once.
    pub(crate) fn ready(&mut self, chunk: ChunkId) -> Option<Chunk> {
        let ready = self.ready.get(&chunk)?;
        // It is used, whichever form serves for it.
        self.stored.touch(&chunk);
        Some(ready)
    }

    /// A chunk that has to be decoded once more.
    pub(crate) fn stored(&mut self, chunk: ChunkId) -> Option<Stored> {
        self.stored.get(&chunk)
    }

    /// Remembers that a chunk was never stored.
    pub(crate) fn keep_fill(&mut self, chunk: ChunkId) {
        self.ready.put(chunk, Self::READY, || Chunk::Fill);
    }

    /// Keeps a chunk that has just been decoded. One that is used up will not be asked for
    /// again soon.
    pub(crate) fn keep(
        &mut self,
        chunk: ChunkId,
        stored: &Stored,
        plain: &Bytes,
        is_used_up: bool,
    ) {
        // The compressed form of noise is not worth its room.
        if stored.bytes.len() < plain.len() / 5 * 4 {
            self.keep_stored(chunk, stored);
        }
        if !is_used_up {
            let bytes = plain.len() + Self::READY;
            self.ready.put(chunk, bytes, || Chunk::Samples(plain.alone()));
        }
    }

    /// Keeps a chunk in the form in which it has arrived.
    pub(crate) fn keep_stored(&mut self, chunk: ChunkId, stored: &Stored) {
        // It may come from here. Then its use has been noted.
        if self.stored.contains(&chunk) {
            return;
        }
        // The blocks around a piece may hold many others.
        if stored.within.as_ref().is_some_and(|it| stored.bytes.len() > 2 * it.place.len()) {
            return;
        }
        let bytes = stored.bytes.len() + stored.path.len() + Self::STORED;
        self.stored.put(chunk, bytes, || Stored {
            bytes: stored.bytes.alone(),
            within: stored.within.clone(),
            path: stored.path.clone(),
        });
        self.ready.set_limit(self.limit - self.stored.bytes());
    }

    /// Lets go of a chunk that may be damaged.
    pub(crate) fn forget(&mut self, chunk: ChunkId) {
        self.stored.remove(&chunk);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::Within;

    #[test]
    fn both_forms_share_the_memory() {
        let mut kept = Kept::new(100_000);
        for x in 0..200 {
            let chunk = ChunkId { level: 0, index: [0, 0, 0, 0, x] };
            let bytes = Bytes::new(vec![0; 1000]);
            let stored = Stored { bytes, within: None, path: "chunk".into() };
            kept.keep(chunk, &stored, &Bytes::new(vec![0; 4000]), false);
            assert!(kept.stored.bytes() + kept.ready.bytes() <= 100_000);
        }
        assert!(kept.stored.bytes() > 70_000 && kept.ready.bytes() > 20_000);
    }

    /// Each of a hundred pieces would count the block that they share.
    #[test]
    fn a_piece_does_not_keep_a_block_that_is_much_larger() {
        let mut kept = Kept::new(100_000);
        let chunk = |x| ChunkId { level: 0, index: [0, 0, 0, 0, x] };
        let mut keep = |x, bytes: usize| {
            let within = Some(Within { size: 100_000, place: 0..1000 });
            let stored = Stored { bytes: Bytes::new(vec![0; bytes]), within, path: "c".into() };
            kept.keep_stored(chunk(x), &stored);
            kept.stored(chunk(x)).is_some()
        };
        assert!(keep(0, 2000), "two pieces in a block");
        assert!(!keep(1, 2001));
    }
}
