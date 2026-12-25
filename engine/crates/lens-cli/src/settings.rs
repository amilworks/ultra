//! What is shown and how: what the interface shows first, or a view as JSON, with the options of
//! the command line on top.

use std::{fs::File, io::Read as _, path::Path};

use anyhow::{Context as _, Result, bail, ensure};
use lens_core::{
    Semantics, SourceInfo,
    view::{ChannelColor, ChannelView, Ignored, Look, View},
};

use crate::{
    arguments::{Channel, Render},
    readers::Readers,
};

/// The largest file with a view as JSON.
const FILE_BYTES: u64 = 1 << 20;

/// The view that the options ask for. Its channels may still lack a window.
pub(crate) fn view(options: &Render, info: &SourceInfo) -> Result<View> {
    let mut view = match &options.view {
        Some(path) => {
            stored(path).with_context(|| format!("cannot use the view {}", path.display()))?
        }
        None => View::first(info),
    };
    view.time = options.time.unwrap_or(view.time);
    view.focus = options.at.unwrap_or(view.focus);
    view.volume.mode = options.mode.unwrap_or(view.volume.mode);
    if !options.channels.is_empty() {
        let shown = |channel: &Channel| {
            let known = view.channels.iter().find(|known| known.channel == channel.number);
            let known = known.copied();
            with(known.unwrap_or_else(|| ChannelView::first(info, channel.number)), channel)
        };
        view.channels = options.channels.iter().map(shown).collect();
    }
    ensure!(!view.channels.is_empty(), "the view shows no channel");
    ensure!(
        options.channels.len() <= 1 || info.semantics != Semantics::Labels,
        "labels are shown one channel at a time"
    );
    // The engine sets no memory aside for this, and the interface does not offer it.
    ensure!(
        options.look != Look::Volume || info.is_volume(),
        "the data is one sample thick and makes no volume"
    );
    // The interface shows what comes closest and says so. Here nobody may be looking.
    match view.for_source(info).1.first() {
        Some(ignored) => bail!("{}", missing(*ignored, &view, info)),
        None => Ok(view),
    }
}

fn stored(path: &Path) -> Result<View> {
    let mut text = String::new();
    File::open(path)?.take(FILE_BYTES).read_to_string(&mut text)?;
    Ok(serde_json::from_str(&text)?)
}

fn with(mut view: ChannelView, channel: &Channel) -> ChannelView {
    view.window = channel.window.or(view.window);
    if let Some(color) = channel.color {
        view.color = ChannelColor::Solid(color);
    }
    view
}

/// What is wrong with a view that asks for something the source does not have.
fn missing(ignored: Ignored, view: &View, info: &SourceInfo) -> String {
    let channels = info.channels.len();
    match ignored {
        Ignored::Time => {
            format!("there is no time point {}, because the data has {}", view.time, info.times)
        }
        Ignored::Focus => {
            let ([x, y, z], [width, height, depth]) = (view.focus.into(), info.size().into());
            let (x, y, z): (f64, f64, f64) = (x, y, z);
            format!(
                "there is no sample {x},{y},{z}, because the data has {width} x {height} x {depth}"
            )
        }
        Ignored::UnknownChannel { channel } => {
            format!("there is no channel {channel}, because the data has {channels}")
        }
        Ignored::RepeatedChannel { channel } => format!("channel {channel} is chosen twice"),
        Ignored::SurplusChannel { .. } => {
            format!("at most {} channels can be shown at once", View::MAX_CHANNELS)
        }
    }
}

/// Gives a window to every channel that has none, from the samples as the interface does.
/// Returns what is to be said about those for which there is none.
pub(crate) fn find_windows(
    view: &mut View,
    info: &SourceInfo,
    readers: &Readers<'_>,
) -> Result<Vec<String>> {
    if !info.has_windows() {
        return Ok(Vec::new());
    }
    let lacking = view.channels.iter_mut().filter(|channel| channel.window.is_none());
    let mut lacking: Vec<_> = lacking.collect();
    let numbers: Vec<u32> = lacking.iter().map(|channel| channel.channel).collect();
    let mut found = readers.windows(&numbers)?;
    if info.semantics == Semantics::Rgb {
        // They share one window. A colour that is nowhere must not make it any wider.
        let another = found.iter().find_map(|window| *window);
        found = found.into_iter().map(|window| window.or(another)).collect();
    }
    let mut remarks = Vec::new();
    for (channel, window) in lacking.iter_mut().zip(found) {
        let number = channel.channel;
        channel.window = window.or_else(|| {
            let whole = info.whole_range(number);
            remarks.push(format!(
                "channel {number} is shown from {} to {}, because its samples are all the same or \
                 cannot be judged. '--channel {number}:LOW:HIGH' chooses another window",
                whole.low, whole.high
            ));
            Some(whole)
        });
    }
    Ok(remarks)
}
