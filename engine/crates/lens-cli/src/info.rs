//! `lens info`: what a store holds, for people or as JSON.

use anyhow::{Context as _, Result};
use lens_core::{
    ChannelInfo, Level, Semantics, SourceInfo, scale_bar::unit_symbol, source::ChunkShape,
};
use lens_data::{Dataset, document::ImageRef};
use serde::Serialize;

use crate::{
    arguments::Info,
    console::{self, plain},
    document::{self, Picture},
    folder::Folder,
};

/// What `--json` prints. The names are those of `Opened` in `lens-web-data`, and of `ultra.plate` in
/// `docs/wire.md`.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Opened<'a> {
    name: Option<&'a str>,
    data_type: &'a str,
    info: &'a SourceInfo,
    notes: &'a [String],
    images: &'a [ImageRef],
    wells: &'a [String],
}

pub(crate) fn show(options: &Info) -> Result<()> {
    let Picture { dataset, wells } = Folder::open(&options.folder)
        .and_then(|folder| document::open(&folder, &options.image))
        .with_context(|| format!("cannot open {}", options.folder.display()))?;
    if options.as_json {
        let opened = Opened {
            name: dataset.name(),
            data_type: dataset.data_type(),
            info: dataset.info(),
            notes: dataset.notes(),
            images: dataset.images(),
            wells: &wells,
        };
        return console::print(&serde_json::to_string_pretty(&opened)?);
    }
    console::print(&describe(&dataset, &wells))
}

fn describe(dataset: &Dataset, wells: &[String]) -> String {
    let info = dataset.info();
    let meaning = match info.semantics {
        Semantics::Intensity => "measured values",
        Semantics::Labels => "labels",
        Semantics::Rgb => "a colour picture",
    };
    let times = match &info.time_axis {
        _ if info.times == 1 => "1 point".to_owned(),
        None => format!("{} points", info.times),
        Some(axis) => {
            let unit = axis.unit.as_deref().map_or("units", unit_symbol);
            format!("{} points, {} {unit} apart", info.times, axis.step)
        }
    };
    let mut spacing: Vec<_> = info.space.spacing().to_array().map(|step| step.to_string()).into();
    if info.size().z == 1 {
        spacing.pop(); // There is no other plane.
    }
    let images = dataset.images().iter().map(|image| match &image.name {
        Some(name) => format!("{}  {name:?}", image.path),
        None => image.path.clone(),
    });
    let parts: [(&str, Vec<String>); 9] = [
        ("name", dataset.name().map(str::to_owned).into_iter().collect()),
        ("samples", vec![format!("{}, {meaning}", dataset.data_type())]),
        ("spacing", vec![format!("{} {}", spacing.join(" x "), info.length_unit())]),
        ("time", vec![times]),
        ("levels", (0..).zip(&info.levels).map(level).collect()),
        ("channels", (0..).zip(&info.channels).map(channel).collect()),
        ("notes", dataset.notes().to_vec()),
        ("wells", rows_of(wells)),
        ("pictures", images.collect()),
    ];
    let mut text = Vec::new();
    for (title, lines) in parts {
        let titles = std::iter::once(title).chain(std::iter::repeat(""));
        text.extend(titles.zip(lines).map(|(title, line)| plain(&format!("{title:<10}{line}"))));
    }
    text.join("\n")
}

/// One line for each row of a plate: `A  1 2 3`.
fn rows_of(wells: &[String]) -> Vec<String> {
    let names: Vec<_> = wells.iter().filter_map(|well| well.split_once('/')).collect();
    let rows = names.chunk_by(|(row, _), (next, _)| row == next);
    let lines = rows.filter_map(|row| {
        let columns: Vec<_> = row.iter().map(|(_, column)| *column).collect();
        Some(format!("{}  {}", row.first()?.0, columns.join(" ")))
    });
    lines.collect()
}

fn level((number, level): (usize, &Level)) -> String {
    let [x, y, z] = level.geometry.size.to_array();
    let chunk = extent(level.container.unwrap_or(level.chunk));
    let mut text = format!("{number}  {x} x {y} x {z} in chunks of {chunk}");
    if level.container.is_some() {
        text += &format!(", read in pieces of {}", extent(level.chunk));
    }
    text
}

fn extent(chunk: ChunkShape) -> String {
    let mut text = format!("{} x {} x {}", chunk.x, chunk.y, chunk.z);
    if chunk.c > 1 {
        text += &format!(", {} channels", chunk.c);
    }
    if chunk.t > 1 {
        text += &format!(", {} time points", chunk.t);
    }
    text
}

fn channel((number, channel): (usize, &ChannelInfo)) -> String {
    let name = channel.name.as_ref().map_or("unnamed".to_owned(), |name| format!("{name:?}"));
    let color = channel.color.map_or("no colour".to_owned(), String::from);
    let window = channel.window.map_or("no window".to_owned(), |window| {
        let unit = channel.unit.as_deref().map(unit_symbol).unwrap_or_default();
        format!("{} to {} {unit}", window.low, window.high).trim_end().to_owned()
    });
    format!("{number}  {name}, {color}, {window}")
}
