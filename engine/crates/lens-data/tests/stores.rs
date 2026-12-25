//! The reader against stores whose every sample is known.
#![expect(clippy::unwrap_used, clippy::panic, reason = "tests")]

use lens_core::{
    Axis, BlockKey, BlockRequest, BlockShape, BrickShape, Level, SourceInfo,
    glam::{DVec3, UVec3},
};
use lens_data::{Answer, Block, Dataset, Document, Event, Fetched, Progress, Reader, ReaderLimits};
use lens_testkit::{Case, Phantom, cases};

fn open(phantom: &Phantom) -> Dataset {
    let document: Document = serde_json::from_str(&phantom.document()).unwrap();
    Dataset::open(&document).unwrap()
}

/// Asks for a block and fetches whatever the reader wants for it.
fn read(reader: &mut Reader, phantom: &Phantom, request: BlockRequest) -> Block {
    reader.read(1, 0, request);
    loop {
        match reader.poll() {
            Progress::Event(Event::Fetch(fetch)) => {
                let chunk = phantom.chunk(&fetch.path);
                reader.fetched(fetch.id, chunk.map_or(Fetched::Absent, Fetched::Bytes));
            }
            Progress::Event(Event::Done { answer: Answer::Block(block), .. }) => return block,
            Progress::Working => {}
            other => panic!("{other:?}"),
        }
    }
}

/// The same description up to rounding: a store keeps positions in the unit of the file.
fn assert_same(expected: &SourceInfo, actual: &SourceInfo, name: &str) {
    let levels = expected.levels.iter().zip(&actual.levels).map(|(expected, actual)| {
        let same = |a: DVec3, b: DVec3| a.abs_diff_eq(b, 1e-12);
        assert!(same(expected.geometry.scale, actual.geometry.scale), "{name}");
        assert!(same(expected.geometry.offset, actual.geometry.offset), "{name}");
        Level { geometry: expected.geometry, ..*actual }
    });
    let actual = SourceInfo { levels: levels.collect(), ..actual.clone() };
    assert_eq!(expected, &actual, "{name}");
}

/// The data sets of all scenes, each once.
fn data_sets() -> Vec<(&'static str, Phantom)> {
    let mut found: Vec<(&str, Phantom)> = Vec::new();
    for Case { name, phantom, .. } in cases() {
        if found.iter().all(|(_, other)| other.info != phantom.info) {
            found.push((name, phantom));
        }
    }
    found
}

/// Reads every fourth data set. Each is cut into bricks in another way.
fn check(part: usize) {
    let shapes = [
        BrickShape::planar(Axis::X),
        BrickShape::planar(Axis::Y),
        BrickShape::planar(Axis::Z),
        BrickShape::from_log2(5, 5, 5).unwrap(),
    ];
    let mine = data_sets().into_iter().skip(part).step_by(shapes.len());
    let mut count = 0;
    for ((name, phantom), brick) in mine.zip(shapes.into_iter().cycle()) {
        count += 1;
        let dataset = open(&phantom);
        assert_same(&phantom.info, dataset.info(), name);
        let mut reader = Reader::new(dataset, ReaderLimits { cache_bytes: 1 << 24, fetches: 4 });
        for (number, level) in (0..).zip(&phantom.info.levels) {
            let bricks = brick.grid(level.geometry.size);
            let shape = BlockShape { bricks, channels: 8, times: 8 };
            let key = BlockKey { level: number, time: 0, channel: 0, coord: [0; 3] };
            let request = BlockRequest { brick, shape, key };
            let block = read(&mut reader, &phantom, request);
            assert_same_samples(&phantom, &request, &block, name);
        }
    }
    assert!(count > 4, "only {count} data sets");
}

#[test]
fn a_store_is_read_as_what_was_written_1() {
    check(0);
}

#[test]
fn a_store_is_read_as_what_was_written_2() {
    check(1);
}

#[test]
fn a_store_is_read_as_what_was_written_3() {
    check(2);
}

#[test]
fn a_store_is_read_as_what_was_written_4() {
    check(3);
}

/// Compares ranges and samples, but not what lies beyond the end of the data.
fn assert_same_samples(phantom: &Phantom, request: &BlockRequest, block: &Block, name: &str) {
    let (expected, samples) = phantom.block(request);
    assert_eq!(expected, block.bricks, "{name}");
    assert_eq!(samples.len(), block.data.len(), "{name}");
    let voxel = phantom.info.voxel;
    let size = usize::try_from(request.brick.bytes(voxel)).unwrap();
    let level = phantom.info.levels.get(request.key.level as usize).unwrap().geometry.size;
    let stored = expected.iter().filter(|(_, stats)| stats.is_stored());
    let bricks = samples.chunks_exact(size).zip(block.data.chunks_exact(size));
    for ((key, _), (expected, actual)) in stored.zip(bricks) {
        let edges = request.brick.stored_size();
        for place in 0..usize::try_from(request.brick.voxels()).unwrap() {
            let at = u32::try_from(place).unwrap();
            let step = UVec3::new(at % edges.x, at / edges.x % edges.y, at / (edges.x * edges.y));
            let mut index = UVec3::from(key.coord) * request.brick.size();
            for (axis, step) in request.brick.order().into_iter().zip(step.to_array()) {
                index[axis.index()] += step;
            }
            if index.cmplt(level).all() {
                assert_eq!(voxel.read(expected, place), voxel.read(actual, place), "{name}");
            }
        }
    }
}
