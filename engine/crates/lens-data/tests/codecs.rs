//! Whole stores as `zarr-python` writes them, read through the door that the engine uses.
//!
//! `fixtures/make.py` made them with Zarr 2.18 and 3.4. Single chunks, with every setting of
//! every codec, are tested next to the decoders.

#![expect(clippy::panic, clippy::unwrap_used, reason = "this is a test")]

use std::collections::BTreeMap;

use lens_core::glam::UVec3;
use lens_data::{
    Answer, ByteRange, Dataset, Document, Event, Fetch, Fetched, OpenError, Progress, Reader,
    ReaderLimits,
};
use serde::Deserialize;
use serde_json::json;

/// A folder with a picture in it.
struct Store {
    name: String,
    files: BTreeMap<String, Vec<u8>>,
    /// What the writer put in. Nothing if it is a store that we refuse to read.
    picture: Option<Picture>,
}

struct Picture {
    /// Along z, y and x.
    shape: [u32; 3],
    /// Every sample as text. Neighbours along x follow each other.
    samples: Vec<String>,
}

/// Everything that the two versions of Zarr wrote.
fn stores() -> impl Iterator<Item = Store> {
    let zarr2 = (include_str!("fixtures/zarr2.json"), &include_bytes!("fixtures/zarr2.bin")[..]);
    let zarr3 = (include_str!("fixtures/zarr3.json"), &include_bytes!("fixtures/zarr3.bin")[..]);
    [zarr2, zarr3].into_iter().flat_map(|(index, bytes)| unpack(index, bytes))
}

fn unpack(index: &str, bytes: &[u8]) -> Vec<Store> {
    #[derive(Deserialize)]
    struct Index {
        versions: BTreeMap<String, String>,
        entries: Vec<Entry>,
    }
    #[derive(Deserialize)]
    struct Entry {
        name: String,
        files: BTreeMap<String, [usize; 2]>,
        #[serde(rename = "type")]
        data_type: Option<String>,
        shape: Option<[u32; 3]>,
        plain: Option<[usize; 2]>,
    }
    let index: Index = serde_json::from_str(index).unwrap();
    let writer = &index.versions["zarr"];
    let part = |[start, length]: [usize; 2]| &bytes[start..start + length];
    let store = |entry: Entry| Store {
        name: format!("Zarr {writer}, {}", entry.name),
        files: entry.files.into_iter().map(|(path, at)| (path, part(at).to_vec())).collect(),
        picture: entry.plain.map(|at| Picture {
            shape: entry.shape.unwrap(),
            samples: as_text(&entry.data_type.unwrap(), part(at)),
        }),
    };
    index.entries.into_iter().map(store).collect()
}

/// Little-endian numbers as text.
fn as_text(data_type: &str, bytes: &[u8]) -> Vec<String> {
    macro_rules! numbers {
        ($type:ty) => {{
            let (samples, _) = bytes.as_chunks();
            samples.iter().map(|&sample| <$type>::from_le_bytes(sample).to_string()).collect()
        }};
    }
    match data_type {
        "|u1" => numbers!(u8),
        "|i1" => numbers!(i8),
        "<u2" => numbers!(u16),
        "<i2" => numbers!(i16),
        "<u4" => numbers!(u32),
        "<f4" => numbers!(f32),
        other => panic!("{other}"),
    }
}

impl Store {
    fn find(name: &str) -> Self {
        stores().find(|store| store.name.ends_with(name)).unwrap()
    }

    fn open(&self) -> Result<Dataset, OpenError> {
        let is_metadata = |path: &str| {
            [".zgroup", ".zarray", ".zattrs", "zarr.json"].iter().any(|end| path.ends_with(end))
        };
        let metadata: BTreeMap<_, _> = (self.files.iter())
            .filter(|(path, _)| is_metadata(path))
            .map(|(path, text)| (path, str::from_utf8(text).unwrap()))
            .collect();
        let document = json!({
            "format": Document::FORMAT, "version": 1, "store": "s/", "metadata": metadata,
        });
        Dataset::open(&serde_json::from_value(document).unwrap())
    }

    fn fetch(&self, fetch: &Fetch) -> Fetched {
        let Some(object) = self.files.get(&fetch.path) else { return Fetched::Absent };
        let place = |number: u64| usize::try_from(number).unwrap();
        Fetched::Bytes(match fetch.range {
            None => object.clone(),
            Some(ByteRange::First { most }) => object[..object.len().min(place(most))].to_vec(),
            Some(ByteRange::From { offset, length }) => {
                object[place(offset)..][..place(length)].to_vec()
            }
            Some(ByteRange::Last { length }) => object[object.len() - place(length)..].to_vec(),
        })
    }

    /// Reads every sample.
    fn read(&self) -> Result<Vec<String>, String> {
        let limits = ReaderLimits { cache_bytes: 1 << 20, fetches: 4 };
        let mut reader = Reader::new(self.open().map_err(|error| error.to_string())?, limits);
        let [nz, ny, nx] = self.picture.as_ref().unwrap().shape;
        let mut samples = vec![String::new(); (nz * ny * nx) as usize];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let place = u64::from((z * ny + y) * nx + x);
                    reader.probe(place, 0, UVec3::new(x, y, z), None, &[0]);
                }
            }
        }
        loop {
            match reader.poll() {
                Progress::Idle => return Ok(samples),
                Progress::Event(Event::Fetch(fetch)) => {
                    reader.fetched(fetch.id, self.fetch(&fetch));
                }
                Progress::Event(Event::Done { job, answer: Answer::Values(values) }) => {
                    samples[usize::try_from(job).unwrap()] = values[0].code.clone().unwrap();
                }
                Progress::Event(Event::Failed { error, .. }) => return Err(error.to_string()),
                _ => {}
            }
        }
    }

    /// What is wrong with the picture, if something is.
    fn complaint(&self) -> Option<String> {
        let wanted = &self.picture.as_ref().unwrap().samples;
        let wrong: Vec<_> = match self.read() {
            Err(error) => return Some(error),
            Ok(found) => (0..wanted.len()).filter(|&i| found.get(i) != wanted.get(i)).collect(),
        };
        (!wrong.is_empty()).then(|| format!("{} wrong samples: {wrong:?}", wrong.len()))
    }
}

#[test]
fn stores_of_real_writers_come_out_right() {
    let mut read = 0;
    for store in stores().filter(|store| store.picture.is_some()) {
        assert_eq!(store.complaint(), None, "{}", store.name);
        read += 1;
    }
    assert_eq!(read, 23);
}

#[test]
fn one_wrong_sample_is_noticed() {
    let mut store = Store::find("Zarr 3.4.2, not compressed");
    // The chunk begins with sample 16 of the first row. Its fourth sample is number 19.
    store.files.get_mut("0/c/0/0/1").unwrap()[4 * 3] ^= 1;
    assert_eq!(store.complaint().unwrap(), "1 wrong samples: [19]");
}

#[test]
fn what_cannot_be_decoded_is_refused_when_the_file_is_opened() {
    let mut refused = 0;
    for store in stores().filter(|store| store.picture.is_none()) {
        let (_, what) = store.name.split_once("refused: ").unwrap();
        let error = store.open().unwrap_err().to_string();
        assert!(error.ends_with(&format!("{what} is not supported")), "{}: {error}", store.name);
        refused += 1;
    }
    assert_eq!(refused, 8);
}

#[test]
fn a_chunk_that_differs_from_its_metadata_says_how() {
    let mut store = Store::find("blosc lz4 bytes");
    let flags = &mut store.files.get_mut("0/c/1/0/1").unwrap()[2];
    *flags = *flags & 0x1f | 2 << 5;
    assert_eq!(store.complaint().unwrap(), "0/c/1/0/1: Blosc with snappy is not supported");
}

#[test]
fn a_damaged_chunk_is_named() {
    let mut store = Store::find("gzip and a checksum");
    store.files.get_mut("0/c/0/1/1").unwrap()[20] ^= 1;
    assert_eq!(store.complaint().unwrap(), "0/c/0/1/1: the checksum does not match");
}
