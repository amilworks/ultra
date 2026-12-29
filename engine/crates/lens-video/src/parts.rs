//! The parts of the file that are there.

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::RangeInclusive,
};

use crate::film::Frame;

/// So much of the file is kept, for a decoder that has to begin again.
const KEPT: usize = 24 << 20;

/// Parts of the file by their numbers.
#[derive(Debug)]
pub(crate) struct Parts {
    size: u32,
    kept: BTreeMap<u32, (Vec<u8>, u64)>,
    bytes: usize,
    uses: u64,
    /// The size of the file.
    file: u64,
    /// Those that were damaged when they came, or whose pictures were. They are fetched past every
    /// cache.
    doubtful: BTreeSet<u32>,
}

impl Parts {
    pub(crate) fn new(size: u32, file: u64) -> Self {
        Self {
            size: size.max(1),
            kept: BTreeMap::new(),
            bytes: 0,
            uses: 0,
            file,
            doubtful: BTreeSet::new(),
        }
    }

    /// The parts that a picture lies in.
    pub(crate) fn of(&self, frame: &Frame) -> RangeInclusive<u32> {
        let part = |byte: u64| u32::try_from(byte / u64::from(self.size)).unwrap_or(u32::MAX);
        let last = (frame.offset + u64::from(frame.size)).saturating_sub(1).max(frame.offset);
        part(frame.offset)..=part(last)
    }

    /// How many bytes a part has, or 0 if the file has no such part.
    pub(crate) fn length(&self, part: u32) -> u32 {
        let begin = u64::from(part) * u64::from(self.size);
        let rest = self.file.saturating_sub(begin).min(self.size.into());
        u32::try_from(rest).unwrap_or(self.size)
    }

    pub(crate) fn has(&self, part: u32) -> bool {
        self.kept.contains_key(&part)
    }

    /// Keeps a part. Those that nobody has used for the longest time go, but none of `needed`.
    pub(crate) fn put(&mut self, part: u32, bytes: Vec<u8>, needed: &BTreeSet<u32>) {
        self.doubtful.remove(&part);
        self.bytes += bytes.len();
        self.uses += 1;
        if let Some((before, _)) = self.kept.insert(part, (bytes, self.uses)) {
            self.bytes -= before.len();
        }
        while self.bytes > KEPT {
            let free = self.kept.iter().filter(|(part, _)| !needed.contains(part));
            let Some((&oldest, _)) = free.min_by_key(|(_, (_, used))| *used) else { return };
            self.forget(oldest);
        }
    }

    fn forget(&mut self, part: u32) {
        if let Some((bytes, _)) = self.kept.remove(&part) {
            self.bytes -= bytes.len();
        }
    }

    /// Throws a part away that may be the reason why something could not be decoded.
    pub(crate) fn doubt(&mut self, part: u32) {
        self.forget(part);
        self.doubtful.insert(part);
    }

    /// Whether a part must not come out of a cache.
    pub(crate) fn is_doubtful(&self, part: u32) -> bool {
        self.doubtful.contains(&part)
    }

    /// The bytes of a picture, if all its parts are there.
    pub(crate) fn read(&mut self, frame: &Frame) -> Option<Vec<u8>> {
        let mut coded = Vec::with_capacity(frame.size as usize);
        self.uses += 1;
        for part in self.of(frame) {
            let (bytes, used) = self.kept.get_mut(&part)?;
            *used = self.uses;
            let begin = u64::from(part) * u64::from(self.size);
            let first = usize::try_from(frame.offset.saturating_sub(begin)).ok()?;
            let rest = bytes.get(first..)?;
            let missing = frame.size as usize - coded.len();
            coded.extend_from_slice(rest.get(..missing.min(rest.len()))?);
        }
        (coded.len() == frame.size as usize).then_some(coded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn frame(offset: u64, size: u32) -> Frame {
        Frame { offset, size, time: None, is_key: false }
    }

    fn none() -> BTreeSet<u32> {
        BTreeSet::new()
    }

    #[test]
    fn a_picture_is_put_together_from_its_parts() {
        let mut parts = Parts::new(4, 10);
        assert_eq!([0, 2, 3].map(|part| parts.length(part)), [4, 2, 0]);
        parts.put(0, vec![0, 1, 2, 3], &none());
        parts.put(2, vec![8, 9], &none());
        assert_eq!(parts.of(&frame(3, 6)), 0..=2);
        assert_eq!(parts.read(&frame(3, 6)), None, "the middle is missing");
        parts.put(1, vec![4, 5, 6, 7], &none());
        assert_eq!(parts.read(&frame(3, 6)), Some(vec![3, 4, 5, 6, 7, 8]));
        assert_eq!(parts.read(&frame(4, 4)), Some(vec![4, 5, 6, 7]));
        assert_eq!(parts.read(&frame(9, 0)), Some(vec![]));
        assert_eq!(parts.of(&frame(4, 4)), 1..=1);
    }

    #[test]
    fn what_was_used_last_stays_and_so_does_what_is_needed() {
        let size = u32::try_from(KEPT / 4).unwrap();
        let mut parts = Parts::new(size, 1 << 40);
        let whole = |part: u32| frame(u64::from(part) * u64::from(size), size);
        for part in 0..4 {
            parts.put(part, vec![0; KEPT / 4], &none());
        }
        assert!(parts.read(&whole(0)).is_some());
        parts.put(4, vec![0; KEPT / 4], &[1].into());
        let there: Vec<_> = (0..5).filter(|&part| parts.has(part)).collect();
        assert_eq!(there, [0, 1, 3, 4]);
        parts.doubt(3);
        assert!(!parts.has(3) && parts.is_doubtful(3));
        parts.put(3, vec![0; KEPT / 4], &none());
        assert!(parts.has(3) && !parts.is_doubtful(3) && parts.bytes == KEPT);
    }
}
