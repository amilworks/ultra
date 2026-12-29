//! Cuts the chunks of all levels out of a decoded picture.

use std::ops::Range;

use crate::{
    blocks::{Band, Blocks},
    color::{Coding, Factors, Row},
    film::{Facts, FilmError, Level},
    picture::Picture,
};

/// A chunk of a level: which one it is along x and y.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    /// The number of the level.
    pub level: u32,
    /// The time point.
    pub time: u32,
    /// Counted in chunks.
    pub x: u32,
    /// Counted in chunks.
    pub y: u32,
}

/// The largest chunk. The server makes none above 1 MiB.
const LARGEST_CHUNK: u64 = 1 << 24;
/// The pixels of the largest block whose sums fit in 32 bits. There is no use for so coarse a level.
const LARGEST_BLOCK: u32 = 1 << 20;
/// The longest side of a picture.
const LONGEST: u32 = 1 << 16;

/// Makes chunks of pictures of one size.
#[derive(Debug)]
pub struct Cutter {
    size: (u32, u32),
    turned: Turned,
    factors: Ranges,
    levels: Vec<Reduced>,
    row: Row,
    blocks: Blocks,
}

/// Which way a decoded picture lies.
#[derive(Clone, Copy, Debug)]
struct Turned {
    /// Whether its rows are columns of the upright picture.
    is_across: bool,
    /// Whether its rows run backwards in the upright picture.
    is_x_mirrored: bool,
    /// Whether the first of its rows is the last one.
    is_y_mirrored: bool,
}

/// A level, and how many pixels of the upright picture a sample covers along x and y.
#[derive(Clone, Copy, Debug)]
struct Reduced {
    level: Level,
    factor: (u32, u32),
}

/// An axis of a chunk, seen from the decoded picture.
#[derive(Clone, Debug)]
struct Side {
    /// The pixels in the decoded picture.
    pixels: Range<u32>,
    is_mirrored: bool,
    factor: u32,
}

impl Side {
    /// Samples from `first` on, `count` of them, of an axis with so many pixels.
    fn new(first: u32, count: u32, factor: u32, pixels: u32, is_mirrored: bool) -> Self {
        let begin = first.saturating_mul(factor).min(pixels);
        let end = first.saturating_add(count).saturating_mul(factor).min(pixels);
        let own = if is_mirrored { pixels - end..pixels - begin } else { begin..end };
        Self { pixels: own, is_mirrored, factor }
    }

    /// How many samples it has.
    fn samples(&self) -> usize {
        self.pixels.len().div_ceil(self.factor as usize)
    }

    /// The pixels of the decoded picture that a sample covers. The last one may have fewer.
    fn covered(&self, sample: usize) -> Range<u32> {
        let length = self.pixels.end - self.pixels.start;
        let first = u32::try_from(sample).unwrap_or(u32::MAX).saturating_mul(self.factor);
        let (first, end) = (first.min(length), first.saturating_add(self.factor).min(length));
        if self.is_mirrored {
            self.pixels.end - end..self.pixels.end - first
        } else {
            self.pixels.start + first..self.pixels.start + end
        }
    }
}

/// The factors for either range of the samples.
#[derive(Clone, Copy, Debug)]
struct Ranges {
    video: Factors,
    full: Factors,
    /// What the file says.
    is_full: bool,
}

impl Ranges {
    /// Those for a picture. What the decoder says of it counts more than what the file says.
    fn of(&self, picture: &Picture) -> &Factors {
        if picture.is_full().unwrap_or(self.is_full) { &self.full } else { &self.video }
    }
}

/// Where the samples of a chunk go.
struct Chunk {
    samples: Vec<u8>,
    /// Of a channel.
    plane: usize,
    /// From one sample to the next one along a decoded row, and from one row to the next.
    step: usize,
    line: usize,
}

impl Cutter {
    /// Checks that the levels belong to the pictures.
    ///
    /// # Errors
    /// If they do not, or if a chunk would be too large.
    pub fn new(facts: &Facts, levels: &[Level]) -> Result<Self, FilmError> {
        let of = |is_full| Coding { is_full, ..facts.coding }.factors().ok_or(FilmError::Facts);
        let factors = Ranges { video: of(false)?, full: of(true)?, is_full: facts.coding.is_full };
        let (width, height) = (facts.width, facts.height);
        let is_right = (1..=LONGEST).contains(&width) && (1..=LONGEST).contains(&height);
        if !is_right || facts.turned > 3 || levels.is_empty() {
            return Err(FilmError::Facts);
        }
        let turned = Turned {
            is_across: facts.turned % 2 == 1,
            is_x_mirrored: facts.turned >= 2,
            is_y_mirrored: matches!(facts.turned, 1 | 2),
        };
        let (x, y) = if turned.is_across { (height, width) } else { (width, height) };
        let levels = levels.iter().map(|&level| {
            let bytes = u64::from(level.chunk_width) * u64::from(level.chunk_height) * 3;
            let factor = (factor(x, level.width)?, factor(y, level.height)?);
            let is_right =
                (1..=LARGEST_CHUNK).contains(&bytes) && factor.0 <= LARGEST_BLOCK / factor.1;
            is_right.then_some(Reduced { level, factor })
        });
        Ok(Self {
            size: (width, height),
            turned,
            factors,
            levels: levels.collect::<Option<_>>().ok_or(FilmError::Facts)?,
            row: Row::default(),
            blocks: Blocks::default(),
        })
    }

    /// Whether a level has this chunk.
    #[must_use]
    pub fn has(&self, place: Place) -> bool {
        self.levels.get(place.level as usize).is_some_and(|Reduced { level, .. }| {
            place.x < level.width.div_ceil(level.chunk_width)
                && place.y < level.height.div_ceil(level.chunk_height)
        })
    }

    /// Makes a chunk: red, then green, then blue, row by row. What is outside the picture is 0. `None`
    /// if there is no such chunk, or if the picture has another size than it should.
    #[must_use]
    pub fn cut(&mut self, picture: &Picture, place: Place) -> Option<Vec<u8>> {
        if !self.has(place) || picture.size() != self.size {
            return None;
        }
        let Reduced { level, factor } = *self.levels.get(place.level as usize)?;
        let Level { chunk_width, chunk_height, .. } = level;
        let (first_x, first_y) = (place.x * chunk_width, place.y * chunk_height);
        let (width, height) = self.size;
        let Turned { is_across, is_x_mirrored, is_y_mirrored } = self.turned;
        let plane = chunk_width as usize * chunk_height as usize;
        let (along, down, step, line) = if is_across {
            let along = Side::new(first_y, chunk_height, factor.1, width, is_x_mirrored);
            let down = Side::new(first_x, chunk_width, factor.0, height, is_y_mirrored);
            (along, down, chunk_width as usize, 1)
        } else {
            let along = Side::new(first_x, chunk_width, factor.0, width, is_x_mirrored);
            let down = Side::new(first_y, chunk_height, factor.1, height, is_y_mirrored);
            (along, down, 1, chunk_width as usize)
        };
        let factors = self.factors.of(picture);
        let mut chunk = Chunk { samples: vec![0; 3 * plane], plane, step, line };
        for sample in 0..down.samples() {
            let (rows, pixels) = (down.covered(sample), along.pixels.clone());
            let samples = if factor == (1, 1) {
                self.row.read(picture, factors, rows.start, pixels);
                &self.row.samples
            } else {
                let Side { is_mirrored: is_from_end, factor, .. } = along;
                let band = Band { rows, pixels, factor, is_from_end };
                self.blocks.read(picture, factors, &band);
                &self.blocks.samples
            };
            for (channel, samples) in samples.iter().enumerate() {
                chunk.write(channel, sample, samples, along.is_mirrored);
            }
        }
        Some(chunk.samples)
    }
}

impl Chunk {
    /// Writes the samples of a channel along a decoded row.
    fn write(&mut self, channel: usize, line: usize, samples: &[u8], is_mirrored: bool) {
        let into = self.samples.get_mut(channel * self.plane + line * self.line..);
        let into = into.unwrap_or_default();
        if self.step == 1 && !is_mirrored {
            if let Some(into) = into.get_mut(..samples.len()) {
                into.copy_from_slice(samples);
            }
            return;
        }
        let into = into.iter_mut().step_by(self.step);
        if is_mirrored {
            into.zip(samples.iter().rev()).for_each(|(into, &sample)| *into = sample);
        } else {
            into.zip(samples).for_each(|(into, &sample)| *into = sample);
        }
    }
}

/// The smallest power of two that makes one size of another.
fn factor(pixels: u32, samples: u32) -> Option<u32> {
    (0..16).map(|power| 1 << power).find(|&factor| pixels.div_ceil(factor) == samples)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::{Coding, Layout, color::tests::defined};

    const CODING: Coding = Coding { red: 0.299, blue: 0.114, is_full: true };

    fn facts(width: u32, height: u32, turned: u8) -> Facts {
        Facts { width, height, turned, coding: CODING, part_bytes: 1, bytes: 1 }
    }

    /// All pixels of the upright picture, by the definition: a decoded pixel goes to the right by 90
    /// degrees so many times. Nothing is rounded or cut off.
    fn upright(picture: &Picture, turned: u8) -> (usize, usize, Vec<[f64; 3]>) {
        let (width, height) = picture.size();
        let mut pixels = Vec::new();
        for y in 0..height {
            pixels.extend((0..width).map(|x| defined(CODING, picture, x, y)));
        }
        let (mut width, mut height) = (width as usize, height as usize);
        for _ in 0..turned {
            let before = pixels.clone();
            for y in 0..height {
                for x in 0..width {
                    pixels[x * height + (height - 1 - y)] = before[y * width + x];
                }
            }
            (width, height) = (height, width);
        }
        (width, height, pixels)
    }

    #[test]
    fn a_picture_is_turned_to_the_right() {
        // Two rows of three pixels, without colour.
        let samples = [[10, 20, 30, 40, 50, 60].as_slice(), &[128; 12]].concat();
        let picture = Picture::new(Layout::I444, 3, 2, samples).unwrap();
        for (turned, width, height, expected) in [
            (0, 3, 2, [10, 20, 30, 40, 50, 60]),
            (1, 2, 3, [40, 10, 50, 20, 60, 30]),
            (2, 3, 2, [60, 50, 40, 30, 20, 10]),
            (3, 2, 3, [30, 60, 20, 50, 10, 40]),
        ] {
            let level = Level { width, height, chunk_width: width, chunk_height: height };
            let mut cutter = Cutter::new(&facts(3, 2, turned), &[level]).unwrap();
            let chunk = cutter.cut(&picture, Place { level: 0, time: 0, x: 0, y: 0 }).unwrap();
            assert_eq!(chunk, expected.repeat(3), "turned {turned} times");
        }
    }

    #[test]
    fn what_the_decoder_says_of_the_range_counts_more_than_what_the_file_says() {
        // Without colour. In the lesser range 16 is black.
        let samples = [[16, 126].as_slice(), &[128; 4]].concat();
        let picture = Picture::new(Layout::I444, 2, 1, samples).unwrap();
        // Both pixels, and their average.
        let [video, full] = [([0, 128], 64), ([16, 126], 71)];
        for (is_file_full, is_full, expected) in [
            (false, None, video),
            (true, None, full),
            (false, Some(true), full),
            (true, Some(false), video),
        ] {
            let coding = Coding { is_full: is_file_full, ..CODING };
            let facts = Facts { coding, ..facts(2, 1, 0) };
            let picture = picture.clone().with_range(is_full);
            for (width, expected) in [(2, expected.0.to_vec()), (1, vec![expected.1])] {
                let level = Level { width, height: 1, chunk_width: width, chunk_height: 1 };
                let mut cutter = Cutter::new(&facts, &[level]).unwrap();
                let chunk = cutter.cut(&picture, Place { level: 0, time: 0, x: 0, y: 0 }).unwrap();
                assert_eq!(chunk, expected.repeat(3), "{is_file_full} {is_full:?} {width}");
            }
        }
    }

    #[test]
    fn levels_that_belong_to_another_picture_are_refused() {
        let level =
            |width, height, chunk| Level { width, height, chunk_width: chunk, chunk_height: chunk };
        assert!(Cutter::new(&facts(9, 5, 1), &[level(5, 9, 4), level(3, 5, 4)]).is_ok());
        for (facts, levels, what) in [
            (facts(9, 5, 0), vec![level(5, 9, 4)], "turned"),
            (facts(9, 5, 0), vec![level(9, 5, 4), level(4, 3, 4)], "rounded down"),
            (facts(9, 5, 0), vec![level(9, 5, 0)], "empty chunks"),
            (facts(9, 5, 0), vec![level(9, 5, 1 << 13)], "large chunks"),
            (facts(9, 5, 4), vec![level(9, 5, 4)], "turned four times"),
            (facts(0, 5, 0), vec![level(0, 5, 4)], "nothing"),
            (facts(9, 5, 0), vec![], "no level"),
            (facts(4096, 4096, 0), vec![level(1, 1, 1)], "too coarse"),
        ] {
            assert_eq!(Cutter::new(&facts, &levels).err(), Some(FilmError::Facts), "{what}");
        }
        let mut cutter = Cutter::new(&facts(9, 5, 0), &[level(9, 5, 4)]).unwrap();
        let other = Picture::new(Layout::I444, 5, 9, vec![0; 135]).unwrap();
        assert!(cutter.cut(&other, Place { level: 0, time: 0, x: 0, y: 0 }).is_none());
        for (level, x, y) in [(1, 0, 0), (0, 3, 0), (0, 0, 2), (0, u32::MAX, 0)] {
            assert!(!cutter.has(Place { level, time: 0, x, y }), "{level} {x} {y}");
        }
    }

    proptest! {
        /// Whichever way a picture lies, and however it is cut: each sample is the average of the
        /// pixels that it covers in the upright picture.
        #[test]
        fn every_sample_is_the_average_of_its_block(
            (width, height) in (1_u32..14, 1_u32..14),
            layout in prop::sample::select(vec![Layout::I420, Layout::Nv12, Layout::I422, Layout::I444]),
            turned in 0_u8..4,
            powers in (0_u32..4, 0_u32..4),
            (chunk_width, chunk_height) in (1_u32..6, 1_u32..6),
            seed in prop::collection::vec(any::<u8>(), 600),
        ) {
            let picture =
                Picture::new(layout, width, height, seed[..layout.bytes(width, height)].to_vec()).unwrap();
            let (columns, rows, pixels) = upright(&picture, turned);
            let (fx, fy) = (1_usize << powers.0, 1_usize << powers.1);
            let level = Level {
                width: u32::try_from(columns.div_ceil(fx)).unwrap(),
                height: u32::try_from(rows.div_ceil(fy)).unwrap(),
                chunk_width,
                chunk_height,
            };
            let mut cutter = Cutter::new(&facts(width, height, turned), &[level]).unwrap();
            let (cw, ch) = (chunk_width as usize, chunk_height as usize);
            for y in 0..level.height.div_ceil(chunk_height) {
                for x in 0..level.width.div_ceil(chunk_width) {
                    let chunk = cutter.cut(&picture, Place { level: 0, time: 0, x, y }).unwrap();
                    prop_assert_eq!(chunk.len(), 3 * cw * ch);
                    for (i, &got) in chunk.iter().enumerate() {
                        let (channel, row, column) = (i / (cw * ch), i / cw % ch, i % cw);
                        let (row, column) = (y as usize * ch + row, x as usize * cw + column);
                        let block: Vec<_> = (row * fy..(row * fy + fy).min(rows))
                            .flat_map(|y| (column * fx..(column * fx + fx).min(columns)).map(move |x| (x, y)))
                            .map(|(x, y)| pixels[y * columns + x][channel])
                            .collect();
                        let count = f64::from(u32::try_from(block.len().max(1)).unwrap());
                        let expected = (block.iter().sum::<f64>() / count).clamp(0.0, 255.0);
                        // The factors are whole numbers, too. That moves a colour by a hair.
                        prop_assert!(
                            (f64::from(got) - expected).abs() < 0.52,
                            "{got}, not {expected}",
                        );
                    }
                }
            }
        }
    }
}
