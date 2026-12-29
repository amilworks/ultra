//! The exported class.

use lens_core::Failure;
use lens_video::{Coding, Facts, Layout, Level, Part, Place, VideoReader};
use wasm_bindgen::prelude::*;

use crate::message::StepMessage;

/// Tells the console where a panic happened, before it ends the module.
#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&info.to_string().into());
    }));
}

/// Makes the chunks of one video.
#[wasm_bindgen]
#[derive(Debug)]
pub struct LensVideo {
    reader: VideoReader,
    bytes: Option<Vec<u8>>,
}

fn part_of(number: Option<u32>) -> Part {
    number.map_or(Part::Index, Part::File)
}

#[wasm_bindgen]
impl LensVideo {
    /// Takes what `ultra.video` says (`docs/wire.md`). `levels` has four numbers for each level: its
    /// width and height, and those of a chunk. `memory_mib` is for decoded pictures, and
    /// `has_software` says whether there is a decoder that does without the hardware.
    ///
    /// # Errors
    /// When the numbers contradict each other.
    #[wasm_bindgen(constructor)]
    pub fn new(
        width: u32,
        height: u32,
        turned: u8,
        red: f64,
        blue: f64,
        is_full: bool,
        part_bytes: u32,
        bytes: u64,
        levels: &[u32],
        times: u32,
        memory_mib: u32,
        has_software: bool,
    ) -> Result<Self, JsError> {
        let coding = Coding { red, blue, is_full };
        let facts = Facts { width, height, turned, coding, part_bytes, bytes };
        let (levels, _) = levels.as_chunks();
        let levels: Vec<_> = levels
            .iter()
            .map(|&[width, height, chunk_width, chunk_height]| Level {
                width,
                height,
                chunk_width,
                chunk_height,
            })
            .collect();
        let memory = (memory_mib as usize) << 20;
        let reader = VideoReader::new(facts, &levels, times, memory, has_software)?;
        Ok(Self { reader, bytes: None })
    }

    /// Asks for a chunk of a level at a time point, `x` and `y` counted in chunks. If what came last was
    /// no good, `is_fresh` makes the reader fetch the file again.
    pub fn read(&mut self, id: u32, level: u32, time: u32, x: u32, y: u32, is_fresh: bool) {
        self.reader.read(id, Place { level, time, x, y }, is_fresh);
    }

    /// Asks for the first chunk of a level at the first time point that has a picture.
    #[wasm_bindgen(js_name = tryOut)]
    pub fn try_out(&mut self, id: u32, level: u32) {
        self.reader.try_out(id, level);
    }

    /// Gives up a request. There will be no answer.
    pub fn cancel(&mut self, id: u32) {
        self.reader.cancel(id);
    }

    /// What was to be fetched is there.
    pub fn arrived(&mut self, part: Option<u32>, bytes: Vec<u8>) {
        self.reader.arrived(part_of(part), bytes);
    }

    /// A fetch has failed. `failure` is JSON of the type `Failure`.
    ///
    /// # Errors
    /// When the text is not a failure.
    pub fn failed(&mut self, part: Option<u32>, failure: &str) -> Result<(), JsError> {
        let failure: Failure = serde_json::from_str(failure)?;
        self.reader.failed(part_of(part), failure);
        Ok(())
    }

    /// A picture has come out of the decoder. Returns whether to copy it and to call `copied`.
    #[wasm_bindgen(js_name = cameOut)]
    pub fn came_out(&mut self, stamp: u32, width: u32, height: u32) -> bool {
        self.reader.came_out(stamp, width, height)
    }

    /// The samples of a picture, in one of the layouts of WebCodecs. Without a layout that is known here
    /// it counts as one that could not be copied. `is_full` is what the decoder says of their range.
    pub fn copied(&mut self, stamp: u32, layout: &str, samples: Vec<u8>, is_full: Option<bool>) {
        let layout = match layout {
            "I420" => Some(Layout::I420),
            "NV12" => Some(Layout::Nv12),
            "I422" => Some(Layout::I422),
            "I444" => Some(Layout::I444),
            _ => None,
        };
        self.reader.copied(stamp, layout.map(|layout| (layout, samples)), is_full);
    }

    /// The decoder has given away everything.
    pub fn finished(&mut self) {
        self.reader.finished();
    }

    /// The decoder has ended with an error.
    pub fn broke(&mut self) {
        self.reader.broke();
    }

    /// The browser needs the decoder for something else. None begins until `rested`.
    #[wasm_bindgen(js_name = takenAway)]
    pub fn taken_away(&mut self) {
        self.reader.taken_away();
    }

    /// The browser may have a decoder again.
    pub fn rested(&mut self) {
        self.reader.rested();
    }

    /// The decoder has had nothing to do and has said nothing for a while.
    pub fn stalled(&mut self) {
        self.reader.stalled();
    }

    /// Whether somebody waits for a chunk.
    #[wasm_bindgen(getter, js_name = isAwaited)]
    #[must_use]
    pub fn is_awaited(&self) -> bool {
        self.reader.is_awaited()
    }

    /// Says what to do next, as JSON of the type `StepMessage`. `queue` is how many pictures wait for
    /// the decoder.
    ///
    /// # Errors
    /// Never in practice.
    pub fn poll(&mut self, queue: u32) -> Result<String, JsError> {
        let (message, bytes) = StepMessage::new(self.reader.poll(queue));
        if bytes.is_some() {
            self.bytes = bytes;
        }
        Ok(serde_json::to_string(&message)?)
    }

    /// The bytes of the last `decode` or `chunk`.
    #[wasm_bindgen(js_name = takeBytes)]
    pub fn take_bytes(&mut self) -> Option<Vec<u8>> {
        self.bytes.take()
    }
}
