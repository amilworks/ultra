//! The exported class.

use js_sys::{Float64Array, Uint8Array};
use lens_core::{Axis, Window, glam::UVec3};
use lens_data::{
    Block, Dataset, Document, Extent, FetchId, Fetched, InSight, Reader, ReaderLimits,
};
use wasm_bindgen::prelude::*;

use crate::message::{EventMessage, Opened};

/// Numbers along x, y and z.
fn vector(numbers: &[u32]) -> UVec3 {
    numbers.first_chunk().map_or(UVec3::ZERO, |numbers| UVec3::from_array(*numbers))
}

/// Tells the console where a panic happened, before it ends the module.
#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&info.to_string().into());
    }));
}

/// Reads one file.
#[wasm_bindgen]
#[derive(Debug)]
pub struct LensReader {
    reader: Reader,
    block: Option<Block>,
}

/// The bricks of a block, ready to travel to the renderer.
#[wasm_bindgen]
#[derive(Debug)]
pub struct BlockMessage {
    stats: Float64Array,
    samples: Uint8Array,
}

#[wasm_bindgen]
impl BlockMessage {
    /// Three numbers per brick.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn stats(&self) -> Float64Array {
        self.stats.clone()
    }

    /// The samples of the bricks that need any.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn samples(&self) -> Uint8Array {
        self.samples.clone()
    }
}

#[wasm_bindgen]
impl LensReader {
    /// Reads a document (`docs/wire.md`). `cache_mib` is the memory for chunks that may be
    /// needed again, `fetches` how many requests may run at the same time.
    ///
    /// # Errors
    /// When the document does not describe a picture this module can read.
    #[wasm_bindgen(constructor)]
    pub fn new(document: &str, cache_mib: u32, fetches: u32) -> Result<Self, JsError> {
        let document: Document = serde_json::from_str(document)
            .map_err(|e| JsError::new(&format!("the document is broken: {e}")))?;
        let limits = ReaderLimits {
            cache_bytes: (cache_mib as usize) << 20,
            fetches: (fetches as usize).max(1),
        };
        Ok(Self { reader: Reader::new(Dataset::open(&document)?, limits), block: None })
    }

    /// What was opened, as JSON of the type `Opened`.
    ///
    /// # Errors
    /// Never in practice.
    pub fn opened(&self) -> Result<String, JsError> {
        Ok(serde_json::to_string(&Opened::new(self.reader.dataset()))?)
    }

    /// Asks for a block. `rank` and `request` come from the renderer.
    ///
    /// # Errors
    /// When the text is not a request.
    pub fn read(&mut self, job: u32, rank: u8, request: &str) -> Result<(), JsError> {
        self.reader.read(job.into(), rank, serde_json::from_str(request)?);
        Ok(())
    }

    /// Asks for the exact values of one level-0 sample in these channels, out of what slices across
    /// x (0), y (1) or z (2) are cut from. `index` is its place along x, y and z.
    pub fn probe(&mut self, job: u32, time: u32, index: &[u32], across: u8, channels: &[u32]) {
        let index = vector(index);
        let across = Axis::ALL.get(usize::from(across)).copied();
        self.reader.probe(job.into(), time, index, across, channels);
    }

    /// Asks for a histogram of a channel between two physical values, or of all values that
    /// are found if one of them is missing.
    pub fn measure(
        &mut self,
        job: u32,
        channel: u32,
        bins: u32,
        low: Option<f64>,
        high: Option<f64>,
    ) {
        let range = low.zip(high).map(|(low, high)| Window::new(low, high));
        self.reader.measure(job.into(), channel, bins.min(1 << 16) as usize, range);
    }

    /// Asks for a display window for a channel whose file does not state one. A glance looks at
    /// a few places only.
    pub fn contrast(&mut self, job: u32, channel: u32, is_glance: bool) {
        let extent = if is_glance { Extent::Glance } else { Extent::Full };
        self.reader.contrast(job.into(), channel, extent);
    }

    /// Asks for a window for what is on screen: samples of level 0 at one time point, drawn from
    /// this level. `ends` is the first of them along x, y and z, and the one behind the last. A
    /// glance looks at a few places of this level only.
    #[wasm_bindgen(js_name = contrastInSight)]
    pub fn contrast_in_sight(
        &mut self,
        job: u32,
        channel: u32,
        time: u32,
        level: u32,
        ends: &[u32],
        is_glance: bool,
    ) {
        let (from, to) = ends.split_at_checked(3).unwrap_or_default();
        let sight = InSight { time, level, ends: [vector(from), vector(to)] };
        let extent = if is_glance { Extent::GlanceAt(sight) } else { Extent::Sight(sight) };
        self.reader.contrast(job.into(), channel, extent);
    }

    /// Asks for the threshold that divides the samples of a channel best in two, at one time point.
    pub fn otsu(&mut self, job: u32, time: u32, channel: u32) {
        self.reader.otsu(job.into(), time, channel);
    }

    /// Gives up a request. There will be no answer.
    pub fn cancel(&mut self, job: u32) {
        self.reader.cancel(job.into());
    }

    /// So many bytes of an answer are there, of this many if that is known. Returns whether another
    /// fetch may begin now.
    pub fn arriving(&mut self, id: u32, bytes: u32, length: Option<u32>) -> bool {
        self.reader.arriving(FetchId(id.into()), bytes.into(), length.map(u64::from))
    }

    /// Bytes have come over the line. That took so long, and so long until the first of them.
    pub fn took(&mut self, id: u32, ms: f64, until_begin_ms: f64) {
        self.reader.took(FetchId(id.into()), ms, until_begin_ms);
    }

    /// The bytes of an answer are there.
    pub fn fetched(&mut self, id: u32, bytes: Vec<u8>) {
        self.reader.fetched(FetchId(id.into()), Fetched::Bytes(bytes));
    }

    /// The store has no such object.
    pub fn absent(&mut self, id: u32) {
        self.reader.fetched(FetchId(id.into()), Fetched::Absent);
    }

    /// A fetch has failed. `failure` is JSON of the type `Failure`.
    ///
    /// # Errors
    /// When the text is not a failure.
    pub fn failed(&mut self, id: u32, failure: &str) -> Result<(), JsError> {
        self.reader.fetched(FetchId(id.into()), Fetched::Failed(serde_json::from_str(failure)?));
        Ok(())
    }

    /// Works for a moment and says what to do next, as JSON of the type `EventMessage`.
    ///
    /// # Errors
    /// Never in practice.
    pub fn poll(&mut self) -> Result<String, JsError> {
        let (message, block) = EventMessage::new(self.reader.poll());
        if block.is_some() {
            self.block = block;
        }
        Ok(serde_json::to_string(&message)?)
    }

    /// The block of the last `block` event. Its buffers can be transferred.
    #[wasm_bindgen(js_name = takeBlock)]
    pub fn take_block(&mut self) -> Option<BlockMessage> {
        let block = self.block.take()?;
        let numbers: Vec<f64> =
            block.bricks.iter().flat_map(|(_, stats)| stats.to_numbers()).collect();
        Some(BlockMessage {
            stats: Float64Array::from(&numbers[..]),
            samples: Uint8Array::from(&block.data[..]),
        })
    }
}
