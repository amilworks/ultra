//! What the server says about a video, and which pictures are in it.

use thiserror::Error;

use crate::{color::Coding, parts::Parts};

/// What `ultra.video` in the document says.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Facts {
    /// Of a decoded picture, before it is turned.
    pub width: u32,
    /// Of a decoded picture, before it is turned.
    pub height: u32,
    /// How often a decoded picture is turned to the right by 90 degrees, from 0 to 3.
    pub turned: u8,
    /// How brightness and colour are written.
    pub coding: Coding,
    /// The size of each part of the file but the last one.
    pub part_bytes: u32,
    /// The size of the file.
    pub bytes: u64,
}

/// One level of the array, upright.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    /// Samples along x.
    pub width: u32,
    /// Samples along y.
    pub height: u32,
    /// Samples of a chunk along x.
    pub chunk_width: u32,
    /// Samples of a chunk along y.
    pub chunk_height: u32,
}

/// Why a video cannot be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum FilmError {
    /// The facts contradict each other, or ask for too much memory.
    #[error("the description of the video is broken")]
    Facts,
    /// The list of the pictures is not one.
    #[error("the list of the pictures is broken")]
    Index,
}

/// A coded picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Where it begins in the file.
    pub offset: u64,
    /// Its size in bytes.
    pub size: u32,
    /// Its time point. Some pictures are only there for others.
    pub time: Option<u32>,
    /// Whether a decoder can begin with it.
    pub is_key: bool,
}

/// The pictures of a video, in the order in which they are decoded.
#[derive(Clone, Debug)]
pub struct Film {
    frames: Vec<Frame>,
    /// The place of the picture of each time point in `frames`.
    places: Vec<u32>,
    /// For each time point the last place of all pictures until then. A decoder gives pictures away in
    /// the order of their time, so it has to have seen all of these.
    last_places: Vec<u32>,
    /// Where a decoder can begin: the place, and the time point from which on it then shows
    /// everything.
    keys: Vec<(u32, u32)>,
}

/// What the list has for each picture.
const ENTRY: usize = 16;
/// No codec lets more pictures come before one that was written earlier.
const REORDERED: u32 = 32;
/// A coded picture that is larger than this is none.
const LARGEST_FRAME: u32 = 1 << 26;

impl Film {
    /// Reads the list of the pictures, for a file of so many bytes.
    ///
    /// # Errors
    /// If it contradicts itself or the size of the file.
    pub fn read(list: &[u8], bytes: u64) -> Result<Self, FilmError> {
        let (entries, rest) = list.as_chunks::<ENTRY>();
        if !rest.is_empty() || u32::try_from(entries.len()).is_err() {
            return Err(FilmError::Index);
        }
        let frames: Vec<_> = entries.iter().map(Frame::read).collect();
        let shown = frames.iter().filter(|frame| frame.time.is_some()).count();
        let mut places = vec![u32::MAX; shown];
        for (place, frame) in (0..).zip(&frames) {
            let fits = frame.offset.checked_add(frame.size.into()).is_some_and(|end| end <= bytes);
            if !fits || frame.size > LARGEST_FRAME {
                return Err(FilmError::Index);
            }
            let Some(time) = frame.time else { continue };
            // As many time points as pictures that are shown, and none twice: then none is missing.
            match places.get_mut(time as usize) {
                Some(free) if *free == u32::MAX => *free = place,
                _ => return Err(FilmError::Index),
            }
        }
        let last_places = places
            .iter()
            .scan(0, |last, &place| {
                *last = place.max(*last);
                Some(*last)
            })
            .collect();
        let keys = Self::keys(&frames);
        Ok(Self { frames, places, last_places, keys })
    }

    /// Pictures after a key in the list may belong before it, and need others that are earlier in the
    /// list. After a key that nobody sees there are none of these (`docs/wire.md`), so everything after it
    /// can be shown.
    fn keys(frames: &[Frame]) -> Vec<(u32, u32)> {
        let mut keys = Vec::new();
        // In a broken list the times go back. A decoder that begins earlier is always right.
        let (mut least, mut least_after) = (u32::MAX, u32::MAX);
        for (place, frame) in frames.iter().enumerate().rev() {
            if frame.is_key {
                least = least.min(frame.time.unwrap_or(least_after));
                keys.push((u32::try_from(place).unwrap_or(u32::MAX), least));
            }
            least_after = least_after.min(frame.time.unwrap_or(u32::MAX));
        }
        keys.reverse();
        keys
    }

    /// In the order in which they are decoded.
    #[must_use]
    pub fn frames(&self) -> &[Frame] {
        &self.frames
    }

    /// The place of the picture of a time point.
    #[must_use]
    pub fn place(&self, time: u32) -> Option<u32> {
        self.places.get(time as usize).copied()
    }

    /// The last place that a decoder has to have seen before it gives away the picture of a time point.
    /// In a broken list that may be the end of the file, and then nobody waits for it.
    #[must_use]
    pub fn last_place(&self, time: u32) -> Option<u32> {
        let farthest = self.place(time)?.saturating_add(REORDERED);
        self.last_places.get(time as usize).map(|&last| last.min(farthest))
    }

    /// The parts of the file in the order in which a decoder needs them, for parts of so many bytes:
    /// from which place on, and the number of the part. One that follows itself is there once.
    pub(crate) fn parts(&self, parts: &Parts) -> Vec<(u32, u32)> {
        let mut needed: Vec<(u32, u32)> = Vec::new();
        for (place, frame) in (0..).zip(&self.frames) {
            for part in parts.of(frame) {
                if needed.last().is_none_or(|&(_, last)| last != part) {
                    needed.push((place, part));
                }
            }
        }
        needed
    }

    /// The first time point that a decoder gets to.
    #[must_use]
    pub fn first(&self) -> Option<u32> {
        self.keys.first().map(|&(_, from)| from).filter(|&from| self.place(from).is_some())
    }

    /// Where a decoder has to begin to show this time point, and from which time point on it then
    /// shows everything. `None` if the file begins in the middle of something.
    #[must_use]
    pub fn begin(&self, time: u32) -> Option<(u32, u32)> {
        let place = self.place(time)?;
        let end = self.keys.partition_point(|&(key, from)| key <= place && from <= time);
        self.keys.get(end.checked_sub(1)?).copied()
    }
}

impl Frame {
    fn read(entry: &[u8; ENTRY]) -> Self {
        let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = *entry;
        let size = u32::from_le_bytes([i, j, k, l]);
        Self {
            offset: u64::from_le_bytes([a, b, c, d, e, f, g, h]),
            size: size & !(1 << 31),
            time: u32::try_from(i32::from_le_bytes([m, n, o, p])).ok(),
            is_key: size >> 31 == 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A list of pictures of 10 bytes each: the time point, -1 for none, and whether it is a key.
    fn list(pictures: &[(i32, bool)]) -> Vec<u8> {
        let entry = |(place, &(time, is_key)): (u64, &(i32, bool))| {
            let size = 10_u32 | u32::from(is_key) << 31;
            [&(10 * place).to_le_bytes()[..], &size.to_le_bytes(), &time.to_le_bytes()].concat()
        };
        (0..).zip(pictures).flat_map(entry).collect()
    }

    #[test]
    fn a_decoder_begins_with_the_last_key_that_everything_needs() {
        // The pictures 3 and 4 come after the second key but are shown before it, and need the first.
        let pictures =
            [(0, true), (2, false), (1, false), (5, true), (3, false), (4, false), (6, false)];
        let film = Film::read(&list(&pictures), 70).unwrap();
        let begins: Vec<_> = (0..8).map(|time| film.begin(time)).collect();
        let (first, second) = (Some((0, 0)), Some((3, 5)));
        assert_eq!(begins, [first, first, first, first, first, second, second, None]);
        assert_eq!(film.place(4), Some(5));
    }

    #[test]
    fn a_key_that_nobody_sees_is_one_for_the_next_picture() {
        let pictures = [(0, true), (1, false), (-1, true), (2, false), (3, false)];
        let film = Film::read(&list(&pictures), 50).unwrap();
        assert_eq!([film.begin(1), film.begin(2)], [Some((0, 0)), Some((2, 2))]);
    }

    /// Whoever cuts a film without coding it again keeps everything from the last key on, and hides what is
    /// before the cut. The first picture that is shown is then often not the first one after the key.
    #[test]
    fn a_film_that_was_cut_shows_all_that_comes_after_the_hidden_key() {
        let pictures = [
            (-1, true),
            (-1, false),
            (1, false),
            (0, false),
            (3, false),
            (2, false),
            (5, true),
            (4, false),
        ];
        let film = Film::read(&list(&pictures), 80).unwrap();
        let begins: Vec<_> = (0..6).map(|time| film.begin(time)).collect();
        let first = Some((0, 0));
        assert_eq!(begins, [first, first, first, first, first, Some((6, 5))]);
    }

    #[test]
    fn a_decoder_needs_all_that_comes_before_a_picture() {
        let pictures = [(0, true), (3, false), (1, false), (2, false), (4, false), (99, false)];
        let mut pictures: Vec<_> = pictures[..5].to_vec();
        // One that was written far too late, as in a broken file.
        pictures.extend((6..100).map(|time| (time, false)));
        pictures.push((5, false));
        let film = Film::read(&list(&pictures), 10 * 100).unwrap();
        let last: Vec<_> = (0..7).map(|time| film.last_place(time)).collect();
        assert_eq!(last, [0, 2, 3, 3, 4, 99, 5 + REORDERED].map(Some));
        assert_eq!(film.last_place(100), None);
    }

    #[test]
    fn parts_are_listed_in_the_order_in_which_they_are_needed() {
        let pictures = [(0, true), (1, false), (2, false), (3, false)];
        let film = Film::read(&list(&pictures), 40).unwrap();
        assert_eq!(film.parts(&Parts::new(20, 40)), [(0, 0), (2, 1)]);
        assert_eq!(
            film.parts(&Parts::new(6, 40)),
            [(0, 0), (0, 1), (1, 2), (1, 3), (2, 4), (3, 5), (3, 6)]
        );
    }

    #[test]
    fn a_recording_that_begins_in_the_middle_has_pictures_that_nobody_can_decode() {
        let film = Film::read(&list(&[(0, false), (1, true), (2, false)]), 30).unwrap();
        assert_eq!([film.begin(0), film.begin(2)], [None, Some((1, 1))]);
    }

    #[test]
    fn a_broken_list_is_refused() {
        let good = list(&[(0, true), (1, false)]);
        assert!(Film::read(&good, 20).is_ok());
        assert!(Film::read(&[], 0).is_ok_and(|film| film.frames().is_empty()));
        for (broken, bytes, what) in [
            (good.clone(), 19, "a picture behind the end"),
            (good[..31].to_vec(), 20, "half an entry"),
            (list(&[(0, true), (0, false)]), 20, "a time point twice"),
            (list(&[(0, true), (2, false)]), 20, "a time point that is missing"),
            ([[0xff; 8].as_slice(), &good[8..]].concat(), 20, "a place that no file has"),
            (
                [&good[..8], &(LARGEST_FRAME + 1).to_le_bytes(), &good[12..]].concat(),
                1 << 40,
                "size",
            ),
        ] {
            assert_eq!(Film::read(&broken, bytes).err(), Some(FilmError::Index), "{what}");
        }
    }
}
