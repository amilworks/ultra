//! How fast chunks of 64³ samples are decoded. The pictures are made up. The commands `zstd`
//! and `gzip` compress them, and where they are missing there is nothing to measure.

#![expect(clippy::panic, clippy::unwrap_used, reason = "this is a benchmark")]

use std::{
    cell::RefCell,
    io::Write as _,
    process::{Command, Stdio},
    time::Duration,
};

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use lens_core::{
    SourceInfo,
    glam::{DVec3, UVec3},
};
use lens_data::{
    Answer, Dataset, Document, Event, FetchId, Fetched, Progress, Reader, ReaderLimits,
};
use lens_testkit::Dice;
use serde_json::json;

const SIZE: u32 = 64;

struct Picture {
    name: &'static str,
    data_type: &'static str,
    /// Bytes in a sample.
    size: usize,
    plain: Vec<u8>,
}

fn pictures() -> [Picture; 3] {
    let mut dice = Dice(1);
    let mut places = |count: usize| -> Vec<DVec3> {
        let mut along = || dice.within(0.0, SIZE.into());
        (0..count).map(|_| DVec3::new(along(), along(), along())).collect()
    };
    let (spots, cells) = (places(40), places(60));

    // Every pixel counts photons. The camera adds a constant.
    let fluorescence = picture(|at, noise| {
        let glow = |spot: &DVec3| 300.0 * (-at.distance_squared(*spot) / 40.0).exp();
        let photons = 12.0 + spots.iter().map(glow).sum::<f64>();
        ((100.0 + photons + photons.sqrt() * noise) as u16).to_le_bytes()
    });
    // Soft tissue inside a skull. The scanner writes the air around it without any noise.
    let head = picture(|at, noise| {
        let density = match at.length() {
            ..52.0 => 40.0 + 15.0 * noise,
            ..56.0 => 900.0 + 60.0 * noise,
            _ => -1024.0,
        };
        (density as i16).to_le_bytes()
    });
    let labels = picture(|at, _| {
        let near = |cell: &DVec3| at.distance_squared(*cell) < 100.0;
        let number = cells.iter().position(near).map_or(0, |cell| 1000 + 37 * cell);
        u32::try_from(number).unwrap().to_le_bytes()
    });
    [
        Picture { name: "fluorescence", data_type: "uint16", size: 2, plain: fluorescence },
        Picture { name: "CT", data_type: "int16", size: 2, plain: head },
        Picture { name: "labels", data_type: "uint32", size: 4, plain: labels },
    ]
}

/// The bytes of all samples. `sample` is given a place and noise around 0 with a standard
/// deviation of 1.
fn picture<const N: usize>(sample: impl Fn(DVec3, f64) -> [u8; N]) -> Vec<u8> {
    let mut dice = Dice(2);
    // Sums of random numbers are close to a normal distribution.
    let mut noise = move || (0..6).map(|_| dice.within(-1.0, 1.0)).sum::<f64>() / 2_f64.sqrt();
    let mut plain = Vec::new();
    for z in 0..SIZE {
        for y in 0..SIZE {
            for x in 0..SIZE {
                plain.extend(sample(UVec3::new(x, y, z).as_dvec3(), noise()));
            }
        }
    }
    plain
}

/// What a command makes of `plain`. `None` if there is no such command.
fn piped(command: &str, options: &[&str], plain: &[u8]) -> Option<Vec<u8>> {
    let mut child = Command::new(command)
        .args(options)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .ok()?;
    let mut input = child.stdin.take()?;
    std::thread::scope(|scope| {
        scope.spawn(move || input.write_all(plain).unwrap());
        Some(child.wait_with_output().ok()?.stdout)
    })
}

/// With the level that Zarr uses by itself.
fn zstd(plain: &[u8]) -> Option<Vec<u8>> {
    piped("zstd", &["-3", "--no-check", "-c"], plain)
}

/// There is no command for Blosc, but the container is simple. The blocks are as large as
/// those that c-blosc makes for zstd.
fn blosc(plain: &[u8], size: usize, bits: bool) -> Option<Vec<u8>> {
    const BLOCK: usize = 256 << 10;
    const ZSTD_NOT_SPLIT: u8 = 0x90;

    let word = |number: usize| u32::try_from(number).unwrap().to_le_bytes();
    let blocks = plain.chunks(BLOCK);
    let start = 16 + 4 * blocks.len();
    let (mut positions, mut streams) = (Vec::new(), Vec::new());
    for block in blocks {
        let stream = zstd(&shuffled(block, size, bits))?;
        positions.extend(word(start + streams.len()));
        streams.extend(word(stream.len()));
        streams.extend(stream);
    }
    let flags = ZSTD_NOT_SPLIT | if bits { 4 } else { 1 };
    let mut chunk = vec![2, 1, flags, u8::try_from(size).unwrap()];
    for number in [plain.len(), BLOCK, start + streams.len()] {
        chunk.extend(word(number));
    }
    chunk.extend(positions);
    chunk.extend(streams);
    Some(chunk)
}

/// Byte 0 of all samples, then byte 1, and so on. With `bits`, each of these parts begins
/// with bit 0 of all its bytes.
fn shuffled(plain: &[u8], size: usize, bits: bool) -> Vec<u8> {
    let samples = plain.len() / size;
    let mut shuffled = vec![0; plain.len()];
    for (i, sample) in plain.chunks_exact(size).enumerate() {
        for (j, byte) in sample.iter().enumerate() {
            if bits {
                for bit in 0..8 {
                    let place = (j * 8 + bit) * samples / 8 + i / 8;
                    shuffled[place] |= (byte >> bit & 1) << (i % 8);
                }
            } else {
                shuffled[j * samples + i] = *byte;
            }
        }
    }
    shuffled
}

/// A chunk for every time point.
fn dataset(data_type: &str, codec: &str) -> Dataset {
    let array = json!({
        "zarr_format": 3, "node_type": "array", "data_type": data_type, "fill_value": 0,
        "shape": [SourceInfo::MAX_AXIS, SIZE, SIZE, SIZE], "chunk_key_encoding": {"name": "default"},
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, SIZE, SIZE, SIZE]}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": codec}],
    });
    let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
        "multiscales": [{"axes": [{"name": "t"}, {"name": "z"}, {"name": "y"}, {"name": "x"}],
                         "datasets": [{"path": "0"}]}],
    }}});
    let document = json!({
        "format": Document::FORMAT, "version": 1, "store": "s/",
        "metadata": {"zarr.json": group.to_string(), "0/zarr.json": array.to_string()},
    });
    Dataset::open(&serde_json::from_value(document).unwrap()).unwrap()
}

/// Asks for a sample of a chunk that was not read before.
fn ask(reader: &mut Reader, time: u32) -> FetchId {
    reader.probe(0, time, UVec3::splat(SIZE / 2), None, &[0]);
    match reader.poll() {
        Progress::Event(Event::Fetch(fetch)) => fetch.id,
        other => panic!("{other:?}"),
    }
}

/// Hands over the chunk and waits for the sample.
fn decode(reader: &mut Reader, chunk: FetchId, stored: Vec<u8>) -> String {
    reader.fetched(chunk, Fetched::Bytes(stored));
    loop {
        match reader.poll() {
            Progress::Event(Event::Done { answer: Answer::Values(mut values), .. }) => {
                return values.pop().unwrap().code.unwrap();
            }
            Progress::Working => {}
            other => panic!("{other:?}"),
        }
    }
}

fn bench(criterion: &mut Criterion) {
    for Picture { name, data_type, size, plain } in pictures() {
        let mut group = criterion.benchmark_group(name);
        group.throughput(Throughput::Bytes(plain.len() as u64));
        group.sample_size(20);
        group.warm_up_time(Duration::from_millis(200));
        group.measurement_time(Duration::from_millis(500));
        for (title, codec, stored) in [
            ("zstd", "zstd", zstd(&plain)),
            ("gzip", "gzip", piped("gzip", &["-5", "-c"], &plain)),
            ("blosc zstd bytes", "blosc", blosc(&plain, size, false)),
            ("blosc zstd bits", "blosc", blosc(&plain, size, true)),
        ] {
            let Some(stored) = stored else { continue };
            let limits = ReaderLimits { cache_bytes: 0, fetches: 1 };
            let reader = RefCell::new(Reader::new(dataset(data_type, codec), limits));
            let mut times = 0..;
            let mut next = || {
                let chunk = ask(&mut reader.borrow_mut(), times.next().unwrap());
                (chunk, stored.clone())
            };
            let read = |(chunk, stored)| decode(&mut reader.borrow_mut(), chunk, stored);

            let middle = plain.len() / 2 + (SIZE as usize * (SIZE as usize + 1) / 2) * size;
            let mut sample = [0; 8];
            sample[..size].copy_from_slice(&plain[middle..middle + size]);
            assert_eq!(read(next()), u64::from_le_bytes(sample).to_string(), "{name}, {title}");

            group.bench_function(title, |bencher| {
                bencher.iter_batched(&mut next, read, BatchSize::PerIteration);
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
