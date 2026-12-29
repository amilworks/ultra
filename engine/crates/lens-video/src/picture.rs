//! Pictures as a decoder gives them.

use std::{ops::Range, sync::Arc};

/// How the samples of a decoded picture lie in memory, without any gaps. The names are those of
/// WebCodecs. All have 8 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Brightness, then the two colours one after the other, with a sample for 2 × 2 pixels.
    I420,
    /// Brightness, then the two colours in turn, with a sample for 2 × 2 pixels.
    Nv12,
    /// Brightness, then the two colours one after the other, with a sample for 2 × 1 pixels.
    I422,
    /// Brightness, then the two colours one after the other, with a sample for each pixel.
    I444,
}

impl Layout {
    /// How many pixels share a sample of colour, along x and y.
    pub(crate) const fn shared(self) -> (u32, u32) {
        match self {
            Self::I420 | Self::Nv12 => (2, 2),
            Self::I422 => (2, 1),
            Self::I444 => (1, 1),
        }
    }

    /// The bytes of a picture of this size.
    #[must_use]
    pub fn bytes(self, width: u32, height: u32) -> usize {
        let (across, down) = self.shared();
        let colors = width.div_ceil(across) as usize * height.div_ceil(down) as usize;
        width as usize * height as usize + 2 * colors
    }
}

/// A decoded picture.
#[derive(Clone, Debug)]
pub struct Picture {
    layout: Layout,
    width: u32,
    height: u32,
    samples: Arc<[u8]>,
    is_full: Option<bool>,
}

/// A row of one of the two colours. The samples of the other one may lie in between.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ColorRow<'a> {
    pub(crate) samples: &'a [u8],
    pub(crate) step: usize,
}

impl ColorRow<'_> {
    /// Some of its samples. Those behind the end are left out.
    pub(crate) fn part(self, range: &Range<usize>) -> Self {
        let end = (range.end * self.step).min(self.samples.len());
        Self { samples: self.samples.get(range.start * self.step..end).unwrap_or_default(), ..self }
    }
}

impl Picture {
    /// `None` if it has another number of samples than it should.
    #[must_use]
    pub fn new(layout: Layout, width: u32, height: u32, samples: Vec<u8>) -> Option<Self> {
        let is_right = width > 0 && height > 0 && samples.len() == layout.bytes(width, height);
        is_right.then(|| Self { layout, width, height, samples: samples.into(), is_full: None })
    }

    /// With what the decoder says of the range: whether black is 0 and white 255, and not 16 and 235.
    /// Some decoders change that of the file.
    #[must_use]
    pub fn with_range(self, is_full: Option<bool>) -> Self {
        Self { is_full, ..self }
    }

    /// `None` if it is that of the file.
    pub(crate) const fn is_full(&self) -> Option<bool> {
        self.is_full
    }

    pub(crate) const fn layout(&self) -> Layout {
        self.layout
    }

    /// Along x and y.
    pub(crate) const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub(crate) fn bytes(&self) -> usize {
        self.samples.len()
    }

    /// The brightness of a row. Empty outside the picture.
    pub(crate) fn brightness(&self, y: u32) -> &[u8] {
        let width = self.width as usize;
        self.samples
            .get(y as usize * width..)
            .and_then(|rows| rows.get(..width))
            .unwrap_or_default()
    }

    /// A row of the blue (0) or the red (1) difference. Rows above the first are the first, and those
    /// below the last are the last.
    pub(crate) fn color(&self, which: usize, y: i64) -> ColorRow<'_> {
        let (across, down) = self.layout.shared();
        let (width, height) = (self.width.div_ceil(across), self.height.div_ceil(down));
        let y = usize::try_from(y.clamp(0, i64::from(height) - 1)).unwrap_or(0);
        let (width, height) = (width as usize, height as usize);
        let base = self.width as usize * self.height as usize;
        let (begin, length, step) = match self.layout {
            Layout::Nv12 => (base + y * 2 * width + which, 2 * width - which, 2),
            _ => (base + (which * height + y) * width, width, 1),
        };
        let samples = self.samples.get(begin..).and_then(|rest| rest.get(..length));
        ColorRow { samples: samples.unwrap_or_default(), step }
    }
}
