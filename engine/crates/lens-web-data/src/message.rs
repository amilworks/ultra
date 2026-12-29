//! What the reader tells its host.

use lens_core::{
    Anatomy, Axis, Failure, SourceInfo,
    histogram::Histogram,
    scale_bar::unit_symbol,
    view::{ChannelView, View},
};
use lens_data::{
    Answer, Block, ByteRange, Contrast, Dataset, Event, FetchId, Otsu, Progress, Value,
    document::ImageRef,
};
use serde::Serialize;

/// What is known about a file after its document was read.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Opened<'a> {
    /// The picture, for the renderer and the interface.
    pub info: &'a SourceInfo,
    /// The type of the samples in the file, such as `uint16`.
    pub data_type: &'a str,
    /// What lengths and times are counted in.
    pub units: Units<'a>,
    /// What slices across x, y and z are called in a patient.
    pub anatomy: [Option<Anatomy>; 3],
    /// When each time point begins, if the steps are not all alike.
    pub moments: Option<&'a [f64]>,
    /// A name to show.
    pub name: Option<&'a str>,
    /// The pictures of a store that holds several.
    pub images: &'a [ImageRef],
    /// Facts the interface discloses. `docs/wire.md` lists the codes.
    pub notes: &'a [String],
    /// A view to start with.
    pub view: View,
    /// How each channel is shown at first, in the view or not.
    pub channels: Vec<ChannelView>,
}

/// Units in their short form.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Units<'a> {
    /// Such as `µm`, or `px` if the file does not say how large its samples are.
    pub length: &'a str,
    /// Such as `s`. `None` if the file does not say it.
    pub time: Option<&'a str>,
}

impl<'a> Opened<'a> {
    /// Describes a data set.
    #[must_use]
    pub fn new(dataset: &'a Dataset) -> Self {
        let info = dataset.info();
        let time = info.time_axis.as_ref().and_then(|axis| axis.unit.as_deref());
        Self {
            info,
            data_type: dataset.data_type(),
            units: Units { length: info.length_unit(), time: time.map(unit_symbol) },
            anatomy: Axis::ALL.map(|normal| info.space.anatomy(normal)),
            moments: dataset.moments(),
            name: dataset.name(),
            images: dataset.images(),
            notes: dataset.notes(),
            view: View::first(info),
            channels: ChannelView::first_of_each(info),
        }
    }
}

/// What to do next.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", rename_all_fields = "camelCase", tag = "kind")]
pub enum EventMessage {
    /// Fetch this and report back.
    Fetch {
        /// To be named in the answer.
        id: u32,
        /// Path in the store.
        path: String,
        /// The value of a `Range` header, or nothing for the whole object.
        #[serde(skip_serializing_if = "Option::is_none")]
        range: Option<String>,
        /// A longer answer is an error and need not be read to its end.
        limit: u64,
        /// The samples that its chunks have inside the picture.
        samples: u64,
        /// Whether the server itself has to answer, and no cache.
        is_fresh: bool,
    },
    /// This fetch is not needed any more. Do not report back.
    Abort {
        /// Its number.
        id: u32,
    },
    /// A block is ready. Call `takeBlock`.
    Block {
        /// The number of the request.
        job: u32,
    },
    /// The values of one sample, one per channel that was asked for.
    Values {
        /// The number of the request.
        job: u32,
        /// Exact numbers.
        values: Vec<Value>,
    },
    /// A histogram.
    Histogram {
        /// The number of the request.
        job: u32,
        /// `null` if no sample has a value.
        histogram: Option<Histogram>,
    },
    /// A display window for a channel.
    Contrast {
        /// The number of the request.
        job: u32,
        /// `null` if there is no difference to show.
        contrast: Option<Contrast>,
    },
    /// The threshold that divides a channel best in two.
    Otsu {
        /// The number of the request.
        job: u32,
        /// `null` if there is none.
        otsu: Option<Otsu>,
    },
    /// A request has failed.
    Failed {
        /// The number of the request.
        job: u32,
        /// What it means for whoever asked.
        failure: Failure,
        /// Which object, and what is wrong with it.
        message: String,
    },
    /// Some work was done and there is more. Look for messages, then poll again.
    Working,
    /// Nothing to do until something is asked or arrives.
    Idle,
}

fn short(number: u64) -> u32 {
    u32::try_from(number).unwrap_or(u32::MAX)
}

impl EventMessage {
    /// Translates what the reader says. A block is returned next to the message, because
    /// it does not travel as text.
    #[must_use]
    pub fn new(progress: Progress) -> (Self, Option<Block>) {
        let event = match progress {
            Progress::Idle => return (Self::Idle, None),
            Progress::Working => return (Self::Working, None),
            Progress::Event(event) => event,
        };
        let message = match event {
            Event::Fetch(fetch) => Self::Fetch {
                id: short(fetch.id.0),
                path: fetch.path,
                range: fetch.range.map(header),
                limit: fetch.limit,
                samples: fetch.samples,
                is_fresh: fetch.is_fresh,
            },
            Event::Abort(FetchId(id)) => Self::Abort { id: short(id) },
            Event::Done { job, answer: Answer::Block(block) } => {
                return (Self::Block { job: short(job) }, Some(block));
            }
            Event::Done { job, answer: Answer::Values(values) } => {
                Self::Values { job: short(job), values }
            }
            Event::Done { job, answer: Answer::Histogram(histogram) } => {
                Self::Histogram { job: short(job), histogram }
            }
            Event::Done { job, answer: Answer::Contrast(contrast) } => {
                Self::Contrast { job: short(job), contrast }
            }
            Event::Done { job, answer: Answer::Otsu(otsu) } => Self::Otsu { job: short(job), otsu },
            Event::Failed { job, error } => Self::Failed {
                job: short(job),
                failure: error.failure(),
                message: error.to_string(),
            },
        };
        (message, None)
    }
}

fn header(range: ByteRange) -> String {
    let from = |offset: u64, length| {
        // The last byte counts. A range is never empty.
        let last = offset.saturating_add(length).saturating_sub(1);
        format!("bytes={offset}-{last}")
    };
    match range {
        // A server stops at the end of the object.
        ByteRange::First { most } => from(0, most),
        ByteRange::From { offset, length } => from(offset, length),
        ByteRange::Last { length } => format!("bytes=-{length}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lens_core::{Window, glam::UVec3};
    use lens_data::Fetch;
    use serde_json::json;

    /// A scan whose slices run from left to right, a little tilted.
    fn scan(channels: u32) -> Dataset {
        let axis = |(name, kind)| json!({"name": name, "type": kind});
        let axes =
            [("t", "time"), ("c", "channel"), ("z", "space"), ("y", "space"), ("x", "space")];
        let group = json!({"multiscales": [{
            "version": "0.4", "axes": axes.map(axis), "datasets": [{"path": "0"}],
        }]});
        let array = json!({
            "zarr_format": 2, "shape": [3, channels, 4, 5, 6], "chunks": [1, 1, 4, 5, 6],
            "dtype": "<i2", "compressor": null, "fill_value": 0, "filters": null, "order": "C",
        });
        let index_to_world = [0.0, 0.1, 2.0, -90.0, 1.0, 0.0, 0.0, -126.0, 0.0, 1.0, -0.2, -72.0];
        let document = serde_json::from_value(json!({
            "format": "ultra-lens", "version": 1, "store": "s/",
            "metadata": {".zattrs": group.to_string(), "0/.zarray": array.to_string()},
            "ultra": {
                "space": {"index_to_world": index_to_world, "unit": "millimeter", "frame": "patient"},
                "time": {"step": 0.5, "unit": "second"},
            },
        }));
        Dataset::open(&document.unwrap()).unwrap()
    }

    #[test]
    fn slices_and_units_are_named_as_people_call_them() {
        let opened = serde_json::to_value(Opened::new(&scan(1))).unwrap();
        assert_eq!(opened["units"], json!({"length": "mm", "time": "s"}));
        assert_eq!(opened["anatomy"], json!(["coronal", "axial", "sagittal"]));
    }

    #[test]
    fn channels_that_are_not_shown_at_first_are_described_too() {
        let dataset = scan(5);
        let opened = Opened::new(&dataset);
        let numbers = |channels: &[ChannelView]| -> Vec<u32> {
            channels.iter().map(|channel| channel.channel).collect()
        };
        assert_eq!(numbers(&opened.view.channels), [0, 1, 2]);
        assert_eq!(numbers(&opened.channels), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_range_includes_its_last_byte() {
        assert_eq!(header(ByteRange::First { most: 4112 }), "bytes=0-4111");
        assert_eq!(header(ByteRange::From { offset: 100, length: 50 }), "bytes=100-149");
        assert_eq!(header(ByteRange::Last { length: 1028 }), "bytes=-1028");
    }

    #[test]
    fn a_whole_object_has_no_range() {
        let path = "0/c/0/1".to_owned();
        let id = FetchId(7);
        let fetch = Fetch { id, path, range: None, limit: 9, samples: 4, is_fresh: true };
        let (message, block) = EventMessage::new(Progress::Event(Event::Fetch(fetch)));
        assert!(block.is_none());
        let text = serde_json::to_string(&message).unwrap();
        let expected =
            r#"{"kind":"fetch","id":7,"path":"0/c/0/1","limit":9,"samples":4,"isFresh":true}"#;
        assert_eq!(text, expected);
    }

    #[test]
    fn there_may_be_no_window() {
        let text = |contrast| {
            let done = Event::Done { job: 3, answer: Answer::Contrast(contrast) };
            serde_json::to_string(&EventMessage::new(Progress::Event(done)).0).unwrap()
        };
        assert_eq!(text(None), r#"{"kind":"contrast","job":3,"contrast":null}"#);
        let (window, range) = (Window::new(2.0, 90.5), Window::new(0.0, 255.0));
        let (middle, outside) = (Some(UVec3::new(12, 30, 4)), None);
        let (is_final, looks_like_labels) = (false, None);
        let found = Contrast { window, range, is_final, middle, outside, looks_like_labels };
        let expected = concat!(
            r#"{"kind":"contrast","job":3,"contrast":{"window":{"low":2.0,"high":90.5},"#,
            r#""range":{"low":0.0,"high":255.0},"isFinal":false,"#,
            r#""middle":[12,30,4],"outside":null,"looksLikeLabels":null}}"#
        );
        assert_eq!(text(Some(found)), expected);
    }
}
