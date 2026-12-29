//! Averages a decoded picture block by block, for the coarser levels.
//!
//! `docs/picture.md`, "Videos", defines it. A pixel is only added to a sum. Its colour would take much
//! longer, so that is computed once for a block.

use std::ops::Range;

use crate::{
    color::{Factors, rows_of_color},
    picture::{Layout, Picture},
};

/// A row of blocks.
#[derive(Clone, Debug)]
pub(crate) struct Band {
    /// The rows of the picture that its blocks cover.
    pub(crate) rows: Range<u32>,
    /// The pixels in each of them.
    pub(crate) pixels: Range<u32>,
    /// How many of these a block has. A power of two.
    pub(crate) factor: u32,
    /// Whether the blocks are counted from the last pixel on. Then the first one may have fewer, else
    /// the last one.
    pub(crate) is_from_end: bool,
}

/// The sums of so many rows fit in 16 bits.
const ROWS: usize = 64;

/// The averages of one band after the other, with room for what comes in between.
#[derive(Debug, Default)]
pub(crate) struct Blocks {
    /// The brightness of each pixel, added up over some rows.
    light: Vec<u16>,
    /// The same for the samples of the two colours, in quarters, as they lie in memory.
    quarters: [Vec<u16>; 2],
    /// Those of one colour.
    line: Vec<u16>,
    /// Sums of ever more pixels of a row, and room for the next ones.
    entries: Vec<u32>,
    halved: Vec<u32>,
    /// Those of whole blocks: brightness, then blue and red in eighths.
    sums: [Vec<u32>; 3],
    /// Red, green and blue of each block, from left to right.
    pub(crate) samples: [Vec<u8>; 3],
}

impl Blocks {
    pub(crate) fn read(&mut self, picture: &Picture, factors: &Factors, band: &Band) {
        let Band { rows, pixels, factor, is_from_end } = band;
        // So many pixels are missing in the first block.
        let missing = if *is_from_end { pixels.len().wrapping_neg() % *factor as usize } else { 0 };
        let count = (missing + pixels.len()).div_ceil(*factor as usize);
        for sums in &mut self.sums {
            sums.clear();
            sums.resize(count, 0);
        }
        for first in rows.clone().step_by(ROWS) {
            self.light.clear();
            self.light.resize(pixels.len(), 0);
            self.quarters.iter_mut().for_each(Vec::clear);
            for y in (first..rows.end).take(ROWS) {
                self.add_row(picture, y, pixels);
            }
            self.add_light(missing, *factor);
            self.add_color(picture.layout(), 0, pixels, missing, *factor);
            self.add_color(picture.layout(), 1, pixels, missing, *factor);
        }
        let height = rows.end - rows.start;
        factors.average(&self.sums, factor * height, &mut self.samples);
        // Only the first or the last block may be smaller.
        let last = if *is_from_end { 0 } else { count - 1 };
        let width = (pixels.end - pixels.start) % factor;
        if width > 0 {
            factors.average_one(&self.sums, last, width * height, &mut self.samples);
        }
    }

    /// Adds a row of the picture to the sums of the pixels and of the samples of colour.
    fn add_row(&mut self, picture: &Picture, y: u32, pixels: &Range<u32>) {
        let row = picture.brightness(y);
        let row = row.get(pixels.start as usize..pixels.end as usize).unwrap_or_default();
        for (sum, &sample) in self.light.iter_mut().zip(row) {
            *sum += u16::from(sample);
        }
        let layout = picture.layout();
        let (across, _) = layout.shared();
        // The last pixel may need the sample after its own.
        let own = (pixels.start / across) as usize..(pixels.end.div_ceil(across) + 1) as usize;
        let (near, far) = rows_of_color(layout, y);
        // Where the two colours lie in turn, the first row has both.
        let rows = if layout == Layout::Nv12 { 1 } else { 2 };
        for (which, sums) in self.quarters.iter_mut().enumerate().take(rows) {
            let [near, far] = [near, far].map(|y| picture.color(which, y).part(&own).samples);
            sums.resize(near.len(), 0);
            for ((sum, &near), &far) in sums.iter_mut().zip(near).zip(far) {
                *sum += 3 * u16::from(near) + u16::from(far);
            }
        }
    }

    fn add_light(&mut self, missing: usize, factor: u32) {
        self.entries.clear();
        self.entries.resize(missing, 0);
        self.entries.extend(self.light.iter().map(|&sum| u32::from(sum)));
        self.add_up(0, factor);
    }

    fn add_color(
        &mut self,
        layout: Layout,
        which: usize,
        pixels: &Range<u32>,
        missing: usize,
        factor: u32,
    ) {
        let [first, second] = &self.quarters;
        self.line.clear();
        match (layout, which) {
            (Layout::Nv12, 0) => self.line.extend(first.as_chunks().0.iter().map(|[blue, _]| blue)),
            (Layout::Nv12, _) => self.line.extend(first.as_chunks().0.iter().map(|[_, red]| red)),
            (_, 0) => self.line.extend(first),
            _ => self.line.extend(second),
        }
        let (across, _) = layout.shared();
        let samples = (pixels.end.div_ceil(across) - pixels.start / across) as usize;
        // Beyond the edge the last one goes on.
        let last = self.line.last().copied().unwrap_or(0);
        self.line.resize(samples + 1, last);
        let own = self.line.iter().copied().map(u32::from);
        let next = own.clone().skip(1);
        self.entries.clear();
        if across == 1 {
            self.entries.resize(missing, 0);
            self.entries.extend(own.take(samples).map(|own| 2 * own));
        } else if factor > 1 && missing.is_multiple_of(2) && pixels.start.is_multiple_of(2) {
            // Two pixels at once: one lies on a sample, and the other one halfway to the next.
            self.entries.resize(missing / 2, 0);
            self.entries.extend(own.clone().zip(next).map(|(own, next)| 3 * own + next));
            if !pixels.end.is_multiple_of(2)
                && let Some((entry, own)) = self.entries.last_mut().zip(own.rev().nth(1))
            {
                *entry = 2 * own;
            }
            return self.add_up(1 + which, factor / 2);
        } else {
            self.entries.resize(missing, 0);
            let pixel = own.zip(next).flat_map(|(own, next)| [2 * own, own + next]);
            let first = (pixels.start % across) as usize;
            self.entries.extend(pixel.skip(first).take(pixels.len()));
        }
        self.add_up(1 + which, factor);
    }

    /// Adds up every so many entries, a power of two, and gives them to the sums of the blocks.
    fn add_up(&mut self, which: usize, count: u32) {
        for _ in 0..count.trailing_zeros() {
            let (pairs, last) = self.entries.as_chunks::<2>();
            self.halved.clear();
            self.halved.extend(pairs.iter().map(|[one, other]| one + other));
            self.halved.extend(last);
            std::mem::swap(&mut self.entries, &mut self.halved);
        }
        let sums = self.sums.get_mut(which).into_iter().flatten();
        sums.zip(&self.entries).for_each(|(sum, entry)| *sum += entry);
    }
}
