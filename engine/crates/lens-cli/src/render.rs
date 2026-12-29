//! `lens render`: from a folder to a PNG.

use std::{
    fs,
    thread::{self, available_parallelism},
    time::Instant,
};

use anyhow::{Context as _, Result};
use lens_core::picture::Picture;
use lens_data::Dataset;
use serde::Serialize;

use crate::{
    arguments::Render, console, document, folder::Folder, host, readers::Readers, reference,
    settings,
};

/// The most threads that read. Few files keep more busy.
const THREADS: usize = 8;

/// A finished picture.
pub(crate) struct Drawn {
    pub(crate) picture: Picture,
    /// The level it shows.
    pub(crate) level: u32,
    /// Whether the store has no chunk for a part of what was read for it.
    pub(crate) has_gaps: bool,
    /// Whether a finer level would suit the pixels, but does not fit into memory.
    pub(crate) is_limited: bool,
    /// When there was something to see, and when it was exact, in milliseconds.
    pub(crate) first: f64,
    pub(crate) exact: f64,
    /// Objects of the store that were asked for until then, and bytes that were read.
    pub(crate) requests: u64,
    pub(crate) bytes: u64,
    /// The name of the GPU, if one was used.
    pub(crate) gpu: Option<String>,
}

/// What `--stats` prints. Times are in milliseconds since the program started.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Stats<'a> {
    opened: f64,
    first_picture: f64,
    exact_picture: f64,
    requests: u64,
    bytes_read: u64,
    gpu: Option<&'a str>,
    level: u32,
}

pub(crate) fn render(options: &Render) -> Result<()> {
    #[expect(clippy::disallowed_methods, reason = "this program does not run in a browser")]
    let start = Instant::now();
    let place = options.folder.display();
    let (folder, dataset) = Folder::open(&options.folder)
        .and_then(|folder| {
            let dataset = document::open(&folder, "")?.dataset;
            Ok((folder, dataset))
        })
        .with_context(|| format!("cannot open {place}"))?;
    let opened = milliseconds(start);
    let drawn = draw(options, &folder, &dataset, start);
    let drawn = drawn.with_context(|| format!("cannot draw {place}"))?;
    if drawn.has_gaps {
        console::say(
            "the store has no data for some places in this picture or right beside it. The fill \
             value stands there",
        );
    }
    if drawn.is_limited {
        console::say(&format!(
            "the picture shows level {}, because a finer one needs too much GPU memory",
            drawn.level
        ));
    }
    if drawn.picture.pixels().iter().all(|&[r, g, b, _]| [r, g, b] == [0; 3]) {
        console::say("the picture is black everywhere");
    }
    let file = &options.picture;
    encode(&drawn.picture)
        .and_then(|content| Ok(fs::write(file, content)?))
        .with_context(|| format!("cannot write {}", file.display()))?;
    if options.with_stats {
        let stats = Stats {
            opened,
            first_picture: drawn.first,
            exact_picture: drawn.exact,
            requests: drawn.requests,
            bytes_read: drawn.bytes,
            gpu: drawn.gpu.as_deref(),
            level: drawn.level,
        };
        console::print(&serde_json::to_string(&stats)?)?;
    }
    Ok(())
}

fn draw(options: &Render, folder: &Folder, dataset: &Dataset, start: Instant) -> Result<Drawn> {
    let info = dataset.info();
    let mut view = settings::view(options, info)?;
    // The reference reads one block after the other. A single thread has all the memory.
    let threads = match options.by_reference {
        true => 1,
        false => available_parallelism().map_or(1, |cores| cores.get().min(THREADS)),
    };
    thread::scope(|scope| {
        let mut readers = Readers::start(scope, folder, dataset, threads)?;
        for remark in settings::find_windows(&mut view, info, &readers)? {
            console::say(&remark);
        }
        if options.by_reference {
            reference::draw(info, &view, options.look, options.size, &readers, start)
        } else {
            host::draw(info, &view, options.look, options.size, &mut readers, start)
        }
    })
}

/// The time since then, to the microsecond.
pub(crate) fn milliseconds(start: Instant) -> f64 {
    (start.elapsed().as_secs_f64() * 1e6).round() / 1e3
}

/// The picture as a PNG that says what its numbers are: sRGB, as every picture of the engine.
fn encode(picture: &Picture) -> Result<Vec<u8>> {
    let mut content = Vec::new();
    let mut encoder = png::Encoder::new(&mut content, picture.size().x, picture.size().y);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    // The usual one makes smaller files, but takes longer than everything before it together.
    encoder.set_compression(png::Compression::Fast);
    encoder.set_source_srgb(png::SrgbRenderingIntent::RelativeColorimetric);
    let samples: Vec<u8> = picture.pixels().iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect();
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&samples)?;
    writer.finish()?;
    Ok(content)
}
