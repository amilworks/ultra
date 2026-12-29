//! From codes to a colour: "Tone", "Colour", "Mixing" and "Extremes" in `docs/picture.md`.

use std::mem;

use lens_core::{
    CodeWindow, SourceInfo, Tone,
    color::MARKS,
    glam::DVec3,
    num,
    tone::OUTSIDE,
    view::{ChannelColor, Mixing, View},
};

/// One code for each visible channel, `None` where it is missing.
pub(crate) type Codes = [Option<f64>; View::MAX_CHANNELS];

/// One visible channel. One without a window is not visible yet.
pub(crate) struct Channel {
    /// Its number in the source.
    pub(crate) number: u32,
    pub(crate) tone: Tone,
    /// Whether a larger code is a larger physical value.
    rising: bool,
    color: ChannelColor,
    marks: bool,
    /// What every sample is compared with before anything else. Then 0 and 1 are its codes.
    threshold: Option<CodeWindow>,
}

impl Channel {
    /// The code that counts for a sample.
    pub(crate) fn counted(&self, code: f64) -> f64 {
        self.threshold.map_or(code, |window| window.normalise(code))
    }

    /// The colour of a brightness.
    pub(crate) fn color(&self, n: f64) -> DVec3 {
        DVec3::from(self.color.at(n))
    }

    /// The code with the larger physical value.
    pub(crate) fn larger(&self, a: f64, b: f64) -> f64 {
        if self.rising { a.max(b) } else { a.min(b) }
    }

    /// The code with the smaller physical value.
    pub(crate) fn smaller(&self, a: f64, b: f64) -> f64 {
        if self.rising { a.min(b) } else { a.max(b) }
    }

    /// The code of brightness 0: the dark end of the window, or the other one if dark and
    /// bright are swapped.
    pub(crate) fn dark(&self) -> f64 {
        if self.tone.invert { self.tone.window.one } else { self.tone.window.zero }
    }
}

/// The visible channels in the order of the view, and how they are mixed.
pub(crate) struct Channels {
    list: Vec<Channel>,
    mixing: Mixing,
}

impl Channels {
    pub(crate) fn new(info: &SourceInfo, view: &View) -> Self {
        let list = view.channels.iter().filter_map(|shown| {
            let scale = info.channels.get(shown.channel as usize)?.scale;
            Some(Channel {
                number: shown.channel,
                tone: shown.tone(scale)?,
                rising: scale.slope() > 0.0,
                color: shown.color,
                marks: shown.marks,
                threshold: None,
            })
        });
        Self { list: list.collect(), mixing: view.mixing }
    }

    /// "Thresholds": compares the samples of a channel before they are averaged, if its window has no
    /// width.
    pub(crate) fn that_compare(mut self) -> Self {
        for channel in self.list.iter_mut().filter(|channel| channel.tone.window.is_threshold()) {
            let answers = CodeWindow { zero: 0.0, one: 1.0 };
            channel.threshold = Some(mem::replace(&mut channel.tone.window, answers));
            channel.rising = true;
        }
        self
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &Channel> {
        self.list.iter()
    }

    /// One code for each channel.
    pub(crate) fn codes(&self, mut code: impl FnMut(&Channel) -> Option<f64>) -> Codes {
        let mut codes = Codes::default();
        for (out, channel) in codes.iter_mut().zip(&self.list) {
            *out = code(channel);
        }
        codes
    }

    /// The channels that have a value, and their brightness.
    fn brightness(&self, codes: &Codes) -> impl Iterator<Item = (&Channel, f64)> {
        let channels = self.list.iter().zip(codes);
        channels.filter_map(|(channel, code)| Some((channel, channel.tone.apply((*code)?))))
    }

    /// Tone, colour and mixing. `None` if no channel has a value.
    pub(crate) fn color(&self, codes: &Codes) -> Option<DVec3> {
        self.brightness(codes)
            .map(|(channel, n)| channel.color(n))
            .reduce(|a, b| match self.mixing {
                Mixing::Add => a + b,
                Mixing::Maximum => a.max(b),
            })
            .map(|color| color.min(DVec3::ONE))
    }

    /// "Marks": what a slice shows if a channel that is marked has a value outside of its window.
    pub(crate) fn mark(&self, codes: &Codes) -> Option<DVec3> {
        let marked = self.list.iter().zip(codes).filter(|(channel, _)| channel.marks);
        let places = marked.filter_map(|(channel, code)| Some(channel.tone.window.place((*code)?)));
        let [below, above] = MARKS.map(|color| DVec3::from(color.unit()));
        places.fold(None, |mark, place| match place {
            _ if place > 1.0 + OUTSIDE => Some(above),
            _ if place < -OUTSIDE => mark.or(Some(below)),
            _ => mark,
        })
    }

    /// The largest brightness, and the channel that is lit: the first in the list, unless a
    /// later one is clearly brighter.
    pub(crate) fn brightest(&self, codes: &Codes) -> Option<(f64, &Channel)> {
        let largest = self.brightness(codes).map(|(_, n)| n).reduce(f64::max)?;
        let (lit, _) = self
            .brightness(codes)
            .reduce(|best, next| if next.1 > best.1 + num::EDGE { next } else { best })?;
        Some((largest, lit))
    }
}

/// An average in which what has no value is left out, however much that is.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Mean {
    sum: f64,
    weight: f64,
}

impl Mean {
    pub(crate) fn add(&mut self, weight: f64, code: f64) {
        self.sum += weight * code;
        self.weight += weight;
    }

    pub(crate) fn finish(self) -> Option<f64> {
        (self.weight > 0.0).then(|| self.sum / self.weight)
    }
}
