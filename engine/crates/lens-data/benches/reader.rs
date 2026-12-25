//! How long it takes from the arrival of bytes to finished bricks. Every measurement makes
//! 64 bricks: 64 µs are one microsecond for each.

#![expect(clippy::unwrap_used, clippy::panic, reason = "this is a benchmark")]

use std::{
    collections::BTreeMap,
    io::Write as _,
    process::{Command, Stdio},
};

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use lens_core::{Axis, BlockKey, BlockRequest, BlockShape, BrickShape};
use lens_data::{
    Answer, Dataset, Document, Event, FetchId, Fetched, Progress, Reader, ReaderLimits,
};
use lens_testkit::Dice;
use serde_json::json;

const BRICKS: u64 = 64;

/// A picture that has as many samples as the bricks, and how it is cut into chunks.
struct Shape {
    name: &'static str,
    brick: BrickShape,
    /// Along z, y and x.
    size: [u32; 3],
    chunk: [u32; 3],
}

const SHAPES: [Shape; 4] = [
    Shape { name: "cubes, same chunks", brick: CUBE, size: [256; 3], chunk: [64; 3] },
    Shape { name: "cubes, other chunks", brick: CUBE, size: [256; 3], chunk: [100; 3] },
    Shape { name: "slices, same chunks", brick: SLICE, size: [64, 256, 256], chunk: [1, 256, 256] },
    Shape {
        name: "slices, other chunks",
        brick: SLICE,
        size: [64, 256, 256],
        chunk: [16, 100, 100],
    },
];
const CUBE: BrickShape = BrickShape::CUBE;
const SLICE: BrickShape = BrickShape::planar(Axis::Z);

fn document(shape: &Shape, data_type: &str, codec: Option<&str>) -> Document {
    let mut codecs = vec![json!({"name": "bytes", "configuration": {"endian": "little"}})];
    codecs.extend(codec.map(|name| json!({"name": name, "configuration": {}})));
    let array = json!({
        "zarr_format": 3, "node_type": "array", "shape": shape.size, "data_type": data_type,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": shape.chunk}},
        "chunk_key_encoding": {"name": "default"}, "fill_value": 0, "codecs": codecs,
    });
    let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
        "multiscales": [{"axes": [{"name": "z"}, {"name": "y"}, {"name": "x"}],
                         "datasets": [{"path": "0"}]}],
    }}});
    let document = json!({
        "format": "ultra-lens", "version": 1, "store": "s/",
        "metadata": {"zarr.json": group.to_string(), "0/zarr.json": array.to_string()},
    });
    serde_json::from_value(document).unwrap()
}

/// A gradient with some noise, as from a camera.
fn plain(shape: &Shape, data_type: &str, seed: u32) -> Vec<u8> {
    let mut dice = Dice(seed.into());
    let mut out = Vec::new();
    let [nz, ny, nx] = shape.chunk;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let noise = u32::try_from(dice.below(8)).unwrap();
                let value = u8::try_from(40 + (x + y + z) / 4 + 8 * seed + noise).unwrap();
                match data_type {
                    "uint8" => out.push(value),
                    "float32" => out.extend((f32::from(value) * 0.1).to_le_bytes()),
                    _ => out.extend((u16::from(value) * 8).to_le_bytes()),
                }
            }
        }
    }
    out
}

/// Compresses like a Zarr writer. `None` where there is no `zstd` command.
fn zstd(plain: &[u8]) -> Option<Vec<u8>> {
    let mut child = Command::new("zstd")
        .args(["-3", "-q", "-c"])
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

/// A reader that waits for everything it has asked for, and the answers.
fn waiting(shape: &Shape, dataset: &Dataset, stored: &[Vec<u8>]) -> (Reader, Vec<FetchedChunk>) {
    let limits = ReaderLimits { cache_bytes: 64 << 20, fetches: usize::MAX };
    let mut reader = Reader::new(dataset.clone(), limits);
    let info = dataset.info();
    let blocks =
        BlockShape::choose(shape.brick, info.levels[0].chunk, info.voxel.size() as u64, 16 << 20);
    let bricks = shape.brick.grid(info.size());
    let mut job = 0;
    for z in 0..bricks.z.div_ceil(blocks.bricks.z) {
        for y in 0..bricks.y.div_ceil(blocks.bricks.y) {
            for x in 0..bricks.x.div_ceil(blocks.bricks.x) {
                let key = BlockKey { level: 0, time: 0, channel: 0, coord: [x, y, z] };
                reader.read(job, 0, BlockRequest { brick: shape.brick, shape: blocks, key });
                job += 1;
            }
        }
    }
    let mut answers = Vec::new();
    while let Progress::Event(Event::Fetch(fetch)) = reader.poll() {
        let content = &stored[answers.len() % stored.len()];
        answers.push((fetch.id, content.clone()));
    }
    (reader, answers)
}

type FetchedChunk = (FetchId, Vec<u8>);

/// Hands over one chunk after the other and takes the blocks as they come.
fn read((mut reader, answers): (Reader, Vec<FetchedChunk>)) -> u64 {
    let mut bricks = 0;
    for (id, bytes) in answers {
        reader.fetched(id, Fetched::Bytes(bytes));
        loop {
            match reader.poll() {
                Progress::Idle => break,
                Progress::Event(Event::Done { answer: Answer::Block(block), .. }) => {
                    bricks += block.bricks.len() as u64;
                }
                Progress::Event(Event::Failed { error, .. }) => panic!("{error}"),
                _ => {}
            }
        }
    }
    bricks
}

fn bench(criterion: &mut Criterion) {
    for shape in SHAPES {
        let mut group = criterion.benchmark_group(shape.name);
        group.throughput(Throughput::Elements(BRICKS));
        group.sample_size(10);
        group.warm_up_time(std::time::Duration::from_millis(200));
        group.measurement_time(std::time::Duration::from_millis(400));
        for data_type in ["uint8", "uint16", "int16", "float32"] {
            let plain: Vec<Vec<u8>> = (0..4).map(|seed| plain(&shape, data_type, seed)).collect();
            let compressed: Option<Vec<Vec<u8>>> = plain.iter().map(|bytes| zstd(bytes)).collect();
            let kinds = BTreeMap::from([(None, Some(plain)), (Some("zstd"), compressed)]);
            for (codec, stored) in kinds {
                let Some(stored) = stored else { continue };
                let dataset = Dataset::open(&document(&shape, data_type, codec)).unwrap();
                assert_eq!(read(waiting(&shape, &dataset, &stored)), BRICKS);
                group.bench_function(
                    format!("{data_type} {}", codec.unwrap_or("uncompressed")),
                    |bencher| {
                        bencher.iter_batched(
                            || waiting(&shape, &dataset, &stored),
                            read,
                            BatchSize::PerIteration,
                        );
                    },
                );
            }
        }
        group.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
