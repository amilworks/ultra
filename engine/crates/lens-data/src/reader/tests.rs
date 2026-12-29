use lens_core::{
    Axis, BlockKey, BlockShape, BrickKey, BrickShape, BrickStats, Failure, VoxelType, cells,
    glam::uvec3, num,
};
use lens_testkit::Dice;
use proptest::prelude::*;
use serde_json::json;

use super::*;
use crate::{
    block::Block,
    codec::{crc32c, tests::blosc},
    container::Cut,
    document::Document,
    probe::Value,
};

mod across;
mod containers;
mod contrast;
mod labels;
mod otsu;
mod scrolling;

/// An array in memory whose samples are a function of their position.
#[derive(Clone, Debug)]
struct Model {
    /// Dimensions of the array by their letter; `?` has no meaning.
    axes: Vec<char>,
    shape: Vec<u64>,
    chunk: Vec<u64>,
    /// Chunks per object, or `None` without sharding.
    shard: Option<Vec<u64>>,
    /// Dimensions of a chunk as they are stored, the slowest first.
    order: Vec<usize>,
    data_type: &'static str,
    big_endian: bool,
    checksum: bool,
    index_at_end: bool,
    /// How chunks are cut into blocks, or `None` without Blosc.
    blocks: Option<Written>,
    seed: u64,
}

/// What a writer of Blosc has done.
#[derive(Clone, Copy, Debug)]
struct Written {
    /// Plain bytes in a block,
    block: usize,
    /// and what the metadata says about it.
    stated: usize,
    /// Whether the bytes of samples were shuffled.
    is_shuffled: bool,
    /// Whether it gave up and left the content as it is.
    is_plain: bool,
    /// The least plain bytes in a piece, for the reader.
    piece: u64,
}

const FILL: i32 = 7;

impl Model {
    fn random(dice: &mut Dice) -> Self {
        let mut axes: Vec<char> =
            "tcz".chars().filter(|_| dice.below(3) > 0).chain("yx".chars()).collect();
        if dice.below(4) == 0 {
            axes.push('?');
        }
        if dice.below(3) == 0 {
            dice.shuffle(&mut axes);
        }
        let shape: Vec<u64> = axes
            .iter()
            .map(|axis| match axis {
                't' | 'c' => dice.between(1, 3),
                '?' => 1,
                'z' => dice.between(1, 24),
                _ => dice.between(1, 70),
            })
            .collect();
        let chunk: Vec<u64> = shape.iter().map(|&size| dice.between(1, size + 3)).collect();
        let mut order: Vec<usize> = (0..axes.len()).collect();
        if dice.below(3) == 0 {
            dice.shuffle(&mut order);
        }
        Self {
            shard: (dice.below(2) == 0).then(|| axes.iter().map(|_| dice.between(1, 3)).collect()),
            axes,
            shape,
            chunk,
            order,
            data_type: dice
                .pick(&["uint8", "int8", "int16", "uint16", "int32", "float32", "float64"]),
            big_endian: dice.below(3) == 0,
            checksum: dice.below(2) == 0,
            index_at_end: dice.below(2) == 0,
            blocks: None,
            seed: dice.roll(),
        }
    }

    /// Which chunks the reader reads in pieces.
    fn cut(&self) -> Cut {
        self.blocks.map_or(Cut::USUAL, |blocks| Cut { chunk: 1, piece: blocks.piece })
    }

    fn document(&self) -> Document {
        let endian = if self.big_endian { "big" } else { "little" };
        let bytes = json!({"name": "bytes", "configuration": {"endian": endian}});
        let mut codecs = vec![
            json!({"name": "transpose", "configuration": {"order": self.order}}),
            bytes.clone(),
        ];
        let mut object = self.chunk.clone();
        if let Some(blocks) = self.blocks {
            let settings = json!({"cname": "lz4", "blocksize": blocks.stated});
            codecs.push(json!({"name": "blosc", "configuration": settings}));
        }
        if self.checksum {
            codecs.push(json!({"name": "crc32c"}));
        }
        if let Some(shard) = &self.shard {
            object = object.iter().zip(shard).map(|(a, b)| a * b).collect();
            codecs = vec![json!({"name": "sharding_indexed", "configuration": {
                "chunk_shape": self.chunk,
                "codecs": codecs,
                "index_codecs": [bytes, {"name": "crc32c"}],
                "index_location": if self.index_at_end { "end" } else { "start" },
            }})];
        }
        let axes: Vec<_> = self.axes.iter().map(|axis| json!({"name": axis.to_string()})).collect();
        let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
            "multiscales": [{"axes": axes, "datasets": [{"path": "0"}]}],
        }}});
        let array = json!({
            "zarr_format": 3, "node_type": "array", "shape": self.shape,
            "data_type": self.data_type, "fill_value": FILL, "codecs": codecs,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": object}},
            "chunk_key_encoding": {"name": "default"},
        });
        serde_json::from_value(json!({
            "format": "ultra-lens", "version": 1, "store": "s/",
            "metadata": {"zarr.json": group.to_string(), "0/zarr.json": array.to_string()},
        }))
        .unwrap()
    }

    /// Whether the chunk at this place was never written.
    fn is_absent(&self, chunk: &[u64]) -> bool {
        Dice(chunk.iter().fold(self.seed, |a, &b| a.wrapping_mul(31).wrapping_add(b))).below(4) == 0
    }

    /// Whether the chunk with the sample `[t, c, z, y, x]` was never written.
    fn is_absent_at(&self, at: [u32; 5]) -> bool {
        let index = |axis| "tczyx".find(axis).map_or(0, |i| u64::from(at[i]));
        let chunk = self.axes.iter().zip(&self.chunk).map(|(&axis, chunk)| index(axis) / chunk);
        self.is_absent(&chunk.collect::<Vec<_>>())
    }

    /// Every sample of the array, the last dimension fastest.
    fn samples(&self) -> Vec<i32> {
        positions(&self.shape).map(|index| self.value(&index)).collect()
    }

    /// The sample at a position in the array.
    fn value(&self, index: &[u64]) -> i32 {
        let chunk: Vec<u64> = index.iter().zip(&self.chunk).map(|(i, c)| i / c).collect();
        if self.is_absent(&chunk) {
            return FILL;
        }
        // Whole areas with one value, so that some bricks need no data.
        let area = index.iter().fold(self.seed, |a, &i| a.wrapping_mul(131).wrapping_add(i / 40));
        if Dice(area).below(3) == 0 {
            return 1;
        }
        let place = index.iter().fold(self.seed, |a, &i| a.wrapping_mul(131).wrapping_add(i));
        i32::try_from(Dice(place).below(120)).unwrap()
    }

    fn encode(&self, value: i32) -> Vec<u8> {
        macro_rules! bytes {
            ($type:ty) => {{
                let value = <$type>::try_from(value).unwrap();
                if self.big_endian { value.to_be_bytes() } else { value.to_le_bytes() }.to_vec()
            }};
        }
        match self.data_type {
            "uint8" => bytes!(u8),
            "int8" => bytes!(i8),
            "int16" => bytes!(i16),
            "uint16" => bytes!(u16),
            "int32" => bytes!(i32),
            "float64" => bytes!(f64),
            _ => {
                let value = f32::from(i16::try_from(value).unwrap());
                if self.big_endian { value.to_be_bytes() } else { value.to_le_bytes() }.to_vec()
            }
        }
    }

    /// The stored bytes of a chunk. Samples outside the array are 99.
    fn chunk(&self, chunk: &[u64]) -> Option<Vec<u8>> {
        if self.is_absent(chunk) {
            return None;
        }
        let mut out = Vec::new();
        let stored: Vec<u64> = self.order.iter().map(|&d| self.chunk[d]).collect();
        for place in positions(&stored) {
            let mut index = vec![0; place.len()];
            for (&d, i) in self.order.iter().zip(place) {
                index[d] = chunk[d] * self.chunk[d] + i;
            }
            let inside = index.iter().zip(&self.shape).all(|(i, size)| i < size);
            out.extend(self.encode(if inside { self.value(&index) } else { 99 }));
        }
        if let Some(blocks) = self.blocks {
            out = blocks.write(&out, self.encode(0).len(), self.seed);
        }
        if self.checksum {
            out.extend(crc32c(&out).to_le_bytes());
        }
        Some(out)
    }

    /// Every object of the array by its path.
    fn store(&self) -> BTreeMap<String, Vec<u8>> {
        let ones = vec![1; self.shape.len()];
        let shard = self.shard.as_ref().unwrap_or(&ones);
        let grid: Vec<u64> = self
            .shape
            .iter()
            .zip(&self.chunk)
            .zip(shard)
            .map(|((size, chunk), shard)| size.div_ceil(chunk * shard))
            .collect();
        let mut store = BTreeMap::new();
        for object in positions(&grid) {
            let path = object.iter().fold("0/c".to_owned(), |path, i| format!("{path}/{i}"));
            let chunks: Vec<Option<Vec<u8>>> = positions(shard)
                .map(|inside| {
                    let place: Vec<u64> = object
                        .iter()
                        .zip(shard)
                        .zip(&inside)
                        .map(|((object, shard), inside)| object * shard + inside)
                        .collect();
                    let starts_inside = place
                        .iter()
                        .zip(&self.chunk)
                        .zip(&self.shape)
                        .all(|((place, chunk), size)| place * chunk < *size);
                    if starts_inside { self.chunk(&place) } else { None }
                })
                .collect();
            if chunks.iter().all(Option::is_none) {
                continue;
            }
            store.insert(path, self.object(chunks));
        }
        store
    }

    fn object(&self, chunks: Vec<Option<Vec<u8>>>) -> Vec<u8> {
        if self.shard.is_none() {
            return chunks.into_iter().flatten().flatten().collect();
        }
        let index_size = chunks.len() * 16 + 4;
        let mut data = vec![0xee; 5];
        let first = if self.index_at_end { 0 } else { index_size as u64 };
        let mut index = Vec::new();
        for chunk in chunks {
            let entry = match chunk {
                None => [u64::MAX; 2],
                Some(chunk) => {
                    let entry = [first + data.len() as u64, chunk.len() as u64];
                    data.extend(chunk);
                    entry
                }
            };
            for number in entry {
                index.extend(match self.big_endian {
                    true => number.to_be_bytes(),
                    false => number.to_le_bytes(),
                });
            }
        }
        index.extend(crc32c(&index).to_le_bytes());
        if self.index_at_end { [data, index].concat() } else { [index, data].concat() }
    }

    /// Where the sample `[t, c, z, y, x]` is among all samples, or `None` outside the
    /// array.
    fn place(&self, at: [u32; 5]) -> Option<usize> {
        let mut place = 0;
        for (&axis, &size) in self.axes.iter().zip(&self.shape) {
            let i = "tczyx".find(axis).map_or(0, |i| u64::from(at[i]));
            if i >= size {
                return None;
            }
            place = place * size + i;
        }
        let missing_axis_used =
            "tczyx".chars().zip(at).any(|(axis, i)| i > 0 && !self.axes.contains(&axis));
        (!missing_axis_used).then(|| usize::try_from(place).unwrap())
    }
}

impl Written {
    /// Writes a chunk. The blocks are in any order.
    fn write(self, plain: &[u8], sample: usize, seed: u64) -> Vec<u8> {
        let bytes = u8::try_from(sample).unwrap();
        let sizes = [plain.len(), self.block.min(plain.len())];
        if self.is_plain {
            let mut chunk = blosc(0x02, bytes, sizes, &[], &[plain]);
            // It is no stream, so nothing says how long it is.
            chunk.drain(16..20);
            let stored = u32::try_from(chunk.len()).unwrap();
            chunk[12..16].copy_from_slice(&stored.to_le_bytes());
            return chunk;
        }
        let shuffled = |block: &[u8]| {
            let whole = block.len() / sample * sample;
            let bytes =
                (0..sample).flat_map(|byte| block[..whole].iter().skip(byte).step_by(sample));
            bytes.chain(&block[whole..]).copied().collect::<Vec<u8>>()
        };
        let blocks = plain.chunks(self.block);
        let streams: Vec<Vec<u8>> = blocks
            .map(|block| if self.is_shuffled { shuffled(block) } else { block.to_vec() })
            .collect();
        let mut order: Vec<usize> = (0..streams.len()).collect();
        Dice(seed).shuffle(&mut order);
        let mut positions = vec![0; streams.len()];
        let mut end = 0;
        for &block in &order {
            positions[block] = end;
            end += 4 + streams[block].len();
        }
        let stored: Vec<&[u8]> = order.iter().map(|&block| &*streams[block]).collect();
        let flags = 1 << 5 | 0x10 | u8::from(self.is_shuffled);
        blosc(flags, bytes, sizes, &positions, &stored)
    }
}

/// All positions in a box, the last dimension fastest.
fn positions(size: &[u64]) -> impl Iterator<Item = Vec<u64>> + use<> {
    let size = size.to_vec();
    (0..size.iter().product::<u64>()).map(move |mut n| {
        let mut place = vec![0; size.len()];
        for (place, size) in place.iter_mut().zip(&size).rev() {
            *place = n % size;
            n /= size;
        }
        place
    })
}

fn cut(object: &[u8], range: Option<ByteRange>) -> Vec<u8> {
    let at = |n: u64| usize::try_from(n).unwrap();
    match range {
        None => object.to_vec(),
        Some(ByteRange::First { most }) => object[..object.len().min(at(most))].to_vec(),
        Some(ByteRange::From { offset, length }) => {
            object[at(offset)..at(offset + length)].to_vec()
        }
        Some(ByteRange::Last { length }) => object[object.len() - at(length)..].to_vec(),
    }
}

/// Fetches like a browser: in any order, and sometimes not at all.
struct Host {
    reader: Reader,
    store: BTreeMap<String, Vec<u8>>,
    waiting: Vec<Fetch>,
    fetches: Vec<Fetch>,
    aborted: Vec<FetchId>,
    finished: Vec<(u64, Result<Answer, ReadError>)>,
    /// How many chunks were decoded.
    decoded: usize,
}

const LIMITS: ReaderLimits = ReaderLimits { cache_bytes: 20_000, fetches: 4 };

impl Host {
    fn new(model: &Model, limits: ReaderLimits) -> Self {
        Self::open_with(&model.document(), model.store(), limits, model.cut())
    }

    fn open(document: &Document, store: BTreeMap<String, Vec<u8>>, limits: ReaderLimits) -> Self {
        Self::open_with(document, store, limits, Cut::USUAL)
    }

    fn open_with(
        document: &Document,
        store: BTreeMap<String, Vec<u8>>,
        limits: ReaderLimits,
        cut: Cut,
    ) -> Self {
        Self {
            reader: Reader::new(Dataset::open_with(document, cut).unwrap(), limits),
            store,
            waiting: Vec::new(),
            fetches: Vec::new(),
            aborted: Vec::new(),
            finished: Vec::new(),
            decoded: 0,
        }
    }

    /// Answers the oldest fetch, which took so long over the line, and lets the reader go on.
    fn answer_after(&mut self, ms: f64) {
        self.reader.took(self.waiting[0].id, ms, 50.0);
        self.answer(0);
        self.work();
    }

    /// Lets the reader work until it needs something.
    fn work(&mut self) {
        loop {
            match self.reader.poll() {
                Progress::Idle => return self.check_books(),
                Progress::Working => self.decoded += 1,
                Progress::Event(Event::Fetch(fetch)) => {
                    self.fetches.push(fetch.clone());
                    self.waiting.push(fetch);
                }
                Progress::Event(Event::Abort(id)) => {
                    let before = self.waiting.len();
                    self.waiting.retain(|fetch| fetch.id != id);
                    assert_eq!(self.waiting.len() + 1, before, "aborts what is under way");
                    self.aborted.push(id);
                }
                Progress::Event(Event::Done { job, answer }) => {
                    self.finished.push((job, Ok(answer)));
                }
                Progress::Event(Event::Failed { job, error }) => {
                    self.finished.push((job, Err(error)));
                }
            }
        }
    }

    /// Whatever somebody misses is on its way.
    fn check_books(&self) {
        let reader = &self.reader;
        let is_open = |id| reader.queue.contains_key(id) || reader.pending.contains_key(id);
        for chunk in reader.tasks.iter().flat_map(|task| &task.missing) {
            let coming = reader.loading.get(chunk).map(|coming| &coming.fetches);
            assert!(coming.is_some_and(|fetches| fetches.iter().any(is_open)), "{chunk:?}");
        }
        assert!(reader.loading_index.values().all(is_open));
        assert!(reader.loading_whole.values().all(|whole| is_open(&whole.id)));
    }

    fn answer(&mut self, at: usize) {
        let fetch = self.waiting.remove(at);
        let result = match self.store.get(&fetch.path) {
            Some(object) => Fetched::Bytes(cut(object, fetch.range)),
            None => Fetched::Absent,
        };
        self.reader.fetched(fetch.id, result);
    }

    /// Runs until everything is answered.
    fn finish(&mut self) {
        self.work();
        while !self.waiting.is_empty() {
            self.answer(0);
            self.work();
        }
    }

    /// The same with answers that are not always what the store has.
    fn finish_with(&mut self, change: impl Fn(&Fetch, Vec<u8>) -> Fetched) {
        self.work();
        while let Some(fetch) = self.waiting.pop() {
            let bytes = cut(&self.store[&fetch.path], fetch.range);
            self.reader.fetched(fetch.id, change(&fetch, bytes));
            self.work();
        }
    }

    fn read(&mut self, request: BlockRequest) -> Result<Block, ReadError> {
        self.reader.read(1, 0, request);
        self.finish();
        self.block()
    }

    /// The answer to the only request.
    fn block(&mut self) -> Result<Block, ReadError> {
        match self.finished.pop() {
            Some((1, Ok(Answer::Block(block)))) => Ok(block),
            Some((1, Err(error))) => Err(error),
            other => panic!("{other:?}"),
        }
    }
}

fn check(model: &Model, truth: &[i32], info: &SourceInfo, request: BlockRequest, block: &Block) {
    assert_eq!(block.request, request);
    let grid = request.brick.grid(info.levels[0].geometry.size);
    let channels = u32::try_from(info.channels.len()).unwrap();
    let keys: Vec<_> = request.shape.bricks_of(request.key, grid, channels, info.times).collect();
    assert!(!keys.is_empty());
    assert_eq!(block.bricks.iter().map(|(key, _)| *key).collect::<Vec<_>>(), keys);

    let voxel = info.voxel.size();
    let brick_bytes = usize::try_from(request.brick.bytes(info.voxel)).unwrap();
    let mut data = block.data.chunks_exact(brick_bytes);
    let [a, b, c] = request.brick.order().map(Axis::index);
    let stored = request.brick.stored_size();
    for (key, stats) in &block.bricks {
        let samples = stats.is_stored().then(|| data.next().unwrap());
        let mut range: Option<(f64, f64)> = None;
        let mut eighths = [None; 8];
        let mut absent = false;
        for (place, step) in positions(&[stored.z, stored.y, stored.x].map(u64::from)).enumerate() {
            let step: Vec<u32> = step.iter().map(|&i| u32::try_from(i).unwrap()).collect();
            let mut index = UVec3::from(key.coord) * request.brick.size();
            let mut eighth = 0;
            for (axis, step) in [c, b, a].into_iter().zip(step) {
                index[axis] += step;
                eighth |= usize::from(step >= request.brick.size()[axis] / 2) << axis;
            }
            let at = [key.time, key.channel, index.z, index.y, index.x];
            let Some(sample) = model.place(at) else { continue };
            let expected = f64::from(truth[sample]);
            absent |= model.is_absent_at(at);
            for range in [&mut range, &mut eighths[eighth]] {
                *range = Some(range.map_or((expected, expected), |(low, high)| {
                    (low.min(expected), high.max(expected))
                }));
            }
            let Some(samples) = samples else { continue };
            let found = decoded(info, &samples[place * voxel..(place + 1) * voxel]);
            assert!((found - expected).abs() < 1e-9, "{at:?}: {found}, not {expected}");
        }
        let varies = |(part, range): (usize, &Option<(f64, f64)>)| {
            u8::from(range.is_some_and(|(low, high)| low < high)) << part
        };
        let is_cut = !request.brick.is_planar();
        let parts = eighths.iter().enumerate().filter(|_| is_cut).map(varies).sum();
        assert_eq!(*stats, BrickStats { range, has_missing: false, absent, parts });
        if let Some(brick) = samples {
            check_cells(info, request.brick, key, brick);
        }
    }
    assert_eq!(data.len(), 0);
}

/// The ranges behind the samples are those of the samples inside the data.
fn check_cells(info: &SourceInfo, shape: BrickShape, key: &BrickKey, brick: &[u8]) {
    let first = UVec3::from(key.coord) * shape.size();
    let inside = (info.levels[0].geometry.size - first).min(shape.size());
    let inside = UVec3::from(shape.order().map(|axis| inside[axis.index()]));
    let samples = usize::try_from(shape.sample_bytes(info.voxel)).unwrap();
    let (samples, ranges) = brick.split_at(samples);
    let mut expected = vec![0; ranges.len()];
    assert!(cells::measure(shape, info.voxel, inside, info.no_data, samples, &mut expected));
    assert_eq!(ranges, expected);
}

fn decoded(info: &SourceInfo, bytes: &[u8]) -> f64 {
    match info.voxel {
        VoxelType::U8 => f64::from(bytes[0]),
        VoxelType::U16 => f64::from(u16::from_le_bytes(bytes.try_into().unwrap())),
        VoxelType::I16 => f64::from(i16::from_le_bytes(bytes.try_into().unwrap())),
        VoxelType::U32 => f64::from(u32::from_le_bytes(bytes.try_into().unwrap())),
        VoxelType::F32 => f64::from(f32::from_le_bytes(bytes.try_into().unwrap())),
    }
}

fn request([i, j, k]: [u8; 3], bricks: [u32; 3], at: [u32; 5]) -> BlockRequest {
    let [time, channel, z, y, x] = at;
    BlockRequest {
        brick: BrickShape::from_log2(i, j, k).unwrap(),
        shape: BlockShape { bricks: bricks.into(), channels: 1, times: 1 },
        key: BlockKey { time, channel, level: 0, coord: [x, y, z] },
    }
}

/// A block that lies at least partly inside the array.
fn random_request(dice: &mut Dice, info: &SourceInfo) -> BlockRequest {
    let log2 = |dice: &mut Dice| u8::try_from(dice.between(2, 5)).unwrap();
    let cube = BrickShape::from_log2(log2(dice), log2(dice), log2(dice)).unwrap();
    let brick = match dice.below(3) {
        0 => BrickShape::planar(dice.pick(&Axis::ALL)),
        _ => cube,
    };
    let few = |dice: &mut Dice| u32::try_from(dice.between(1, 3)).unwrap();
    let shape = BlockShape {
        bricks: uvec3(few(dice), few(dice), few(dice)),
        channels: few(dice),
        times: few(dice),
    };
    let mut place = |bricks: u32, per_block: u32| {
        u32::try_from(dice.below(u64::from(bricks.div_ceil(per_block)))).unwrap()
    };
    let grid = brick.grid(info.levels[0].geometry.size);
    let channels = u32::try_from(info.channels.len()).unwrap();
    let key = BlockKey {
        time: place(info.times, shape.times),
        channel: place(channels, shape.channels),
        level: 0,
        coord: [
            place(grid.x, shape.bricks.x),
            place(grid.y, shape.bricks.y),
            place(grid.z, shape.bricks.z),
        ],
    };
    BlockRequest { brick, shape, key }
}

/// Any layout, any order of answers, lost connections, withdrawn requests: every answer
/// that comes holds exactly the samples of the array.
mod every_sample_arrives_in_its_place {
    use super::*;

    // Several tests, so that they run at the same time.
    proptest! {
        // The variable `PROPTEST_CASES`, which is 256 if it is not set, makes them more thorough.
        #![proptest_config({
            let usual = ProptestConfig::default();
            ProptestConfig { cases: usual.cases / 4, ..usual }
        })]

        #[test]
        fn in_single_chunks(seed: u64) {
            exchange(seed, single_chunks)?;
        }

        #[test]
        fn in_shards(seed: u64) {
            exchange(seed, shards)?;
        }

        #[test]
        fn in_large_chunks(seed: u64) {
            exchange(seed, large_chunks)?;
        }

        #[test]
        fn in_pieces_of_chunks(seed: u64) {
            exchange(seed, containers)?;
        }
    }

    /// Two channels in chunks that reach beyond the picture, as big-endian numbers of 32 bits.
    #[test]
    fn in_a_case_that_has_failed_before() {
        for model in [single_chunks, shards, large_chunks] {
            exchange(10_514_421_114_023_723_335, model).unwrap();
        }
    }

    fn single_chunks(dice: &mut Dice) -> Model {
        Model { shard: None, ..Model::random(dice) }
    }

    fn shards(dice: &mut Dice) -> Model {
        let model = Model::random(dice);
        let shard = model.axes.iter().map(|_| dice.between(1, 3)).collect();
        Model { shard: Some(shard), ..model }
    }

    fn large_chunks(dice: &mut Dice) -> Model {
        let model = Model::random(dice);
        Model { chunk: model.shape.clone(), ..model }
    }

    /// Chunks of Blosc, most of which are read in pieces. The metadata may be wrong about their
    /// blocks.
    fn containers(dice: &mut Dice) -> Model {
        let model = Model::random(dice);
        let sample = model.encode(0).len();
        let plain = model.chunk.iter().product::<u64>() * sample as u64;
        // Smaller ones would need three bytes for one.
        let most = dice.pick(&[600, 20_000]);
        let block = usize::try_from(dice.between(plain.min(16), plain.min(most))).unwrap();
        let blocks = Written {
            block,
            stated: match dice.below(4) {
                0 => usize::try_from(dice.between(1, 600)).unwrap(),
                _ => block,
            },
            is_shuffled: dice.below(2) == 0,
            is_plain: dice.below(6) == 0,
            piece: dice.between(1, plain / 3 + 1),
        };
        let order = if dice.below(8) == 0 { model.order } else { (0..model.shape.len()).collect() };
        Model { shard: None, checksum: false, order, blocks: Some(blocks), ..model }
    }

    fn exchange(seed: u64, model: fn(&mut Dice) -> Model) -> Result<(), TestCaseError> {
        let dice = &mut Dice(seed);
        let model = &model(dice);
        let samples = model.samples();
        let mut host = Host::new(model, LIMITS);
        // With gaps, a piece may need several fetches, and some of them bring others along.
        host.reader.gap = dice.pick(&[0, 500, GAP]);
        let info = host.reader.dataset().info().clone();
        let mut open: BTreeMap<u64, BlockRequest> = BTreeMap::new();
        let mut to_do: Vec<BlockRequest> = (0..6).map(|_| random_request(dice, &info)).collect();
        let mut job = 0;
        let mut losses = 6;
        while !(to_do.is_empty() && open.is_empty()) {
            if let Some(request) = to_do.pop() {
                job += 1;
                open.insert(job, request);
                host.reader.read(job, u8::try_from(job % 3).unwrap(), request);
            }
            if dice.below(8) == 0
                && let Some((job, request)) = open.pop_first()
            {
                host.reader.cancel(job);
                // Whoever has turned away may come back.
                if dice.below(2) == 0 {
                    to_do.push(request);
                }
            }
            host.work();
            prop_assert!(host.waiting.len() <= LIMITS.fetches);
            for (job, answer) in std::mem::take(&mut host.finished) {
                let request = open.remove(&job).expect("answered once, and not after a cancel");
                match answer {
                    Ok(Answer::Block(block)) => check(model, &samples, &info, request, &block),
                    Err(error) => {
                        prop_assert_eq!(error.failure(), Failure::Server, "{}", error);
                        to_do.push(request);
                    }
                    Ok(other) => panic!("{other:?}"),
                }
            }
            if host.waiting.is_empty() {
                prop_assert!(open.is_empty(), "nothing is under way, but {open:?} are open");
                continue;
            }
            let at = usize::try_from(dice.below(host.waiting.len() as u64)).unwrap();
            if losses > 0 && dice.below(5) == 0 {
                losses -= 1;
                let fetch = host.waiting.remove(at);
                // A cache may have kept something that is no good. The server never sends it.
                let result = match host.store.get(&fetch.path) {
                    Some(object) if !fetch.is_fresh && dice.below(2) == 0 => {
                        let mut bytes = cut(object, fetch.range);
                        bytes.pop();
                        Fetched::Bytes(bytes)
                    }
                    _ => Fetched::Failed(Failure::Server),
                };
                host.reader.fetched(fetch.id, result);
            } else {
                host.answer(at);
            }
        }
        // Nothing is left behind.
        let reader = &host.reader;
        prop_assert!(reader.tasks.is_empty() && reader.pending.is_empty());
        prop_assert!(reader.queue.is_empty() && reader.arrived.is_empty());
        prop_assert!(reader.loading.is_empty() && reader.loading_index.is_empty());
        prop_assert!(reader.loading_whole.is_empty());
        Ok(())
    }
}

/// A plane of 64 × 64 samples in chunks of 16 × 16, four of which make a shard's row.
fn plane(shard: Option<Vec<u64>>) -> Model {
    let mut seed = 0;
    loop {
        let model = Model {
            axes: vec!['y', 'x'],
            shape: vec![64, 64],
            chunk: vec![16, 16],
            shard: shard.clone(),
            order: vec![0, 1],
            data_type: "uint16",
            big_endian: false,
            checksum: true,
            index_at_end: true,
            blocks: None,
            seed,
        };
        // All chunks are stored.
        if positions(&[4, 4]).all(|chunk| !model.is_absent(&chunk)) {
            return model;
        }
        seed += 1;
    }
}

const WHOLE: [u8; 3] = [6, 6, 0];

#[test]
fn chunks_are_fetched_once_for_everyone() {
    let mut host = Host::new(&plane(None), LIMITS);
    let whole = request(WHOLE, [1; 3], [0; 5]);
    host.reader.read(1, 0, whole);
    host.reader.read(2, 0, whole);
    host.finish();
    assert_eq!(host.fetches.len(), 16);
    assert_eq!(host.finished.len(), 2);
}

#[test]
fn neighbours_in_a_shard_are_fetched_together() {
    let model = plane(Some(vec![4, 4]));
    let mut host = Host::new(&model, LIMITS);
    let block = host.read(request(WHOLE, [1; 3], [0; 5])).unwrap();
    check(&model, &model.samples(), host.reader.dataset().info(), block.request, &block);
    let ranges: Vec<_> = host.fetches.iter().map(|fetch| fetch.range).collect();
    let chunks = ByteRange::From { offset: 5, length: 16 * (512 + 4) };
    assert_eq!(ranges, [Some(ByteRange::Last { length: 16 * 16 + 4 }), Some(chunks)]);
    // The index is not fetched again.
    host.read(request([4, 4, 0], [1; 3], [0, 0, 0, 3, 3])).unwrap();
    assert_eq!(host.fetches.len(), 3);
}

/// A host tells from it how fast the line is. Chunks at the edge are mostly empty.
#[test]
fn a_fetch_says_how_much_of_the_picture_it_brings() {
    let mut model = plane(None);
    model.shape = vec![64, 55];
    let mut host = Host::new(&model, LIMITS);
    host.read(request(WHOLE, [1; 3], [0; 5])).unwrap();
    let samples: Vec<_> = host.fetches.iter().map(|fetch| fetch.samples).collect();
    assert_eq!(samples[..4], [256, 256, 256, 16 * 7]);
    let model = plane(Some(vec![4, 4]));
    let mut host = Host::new(&model, LIMITS);
    host.read(request(WHOLE, [1; 3], [0; 5])).unwrap();
    let samples: Vec<_> = host.fetches.iter().map(|fetch| fetch.samples).collect();
    assert_eq!(samples, [0, 64 * 64], "an index has none");
}

/// One fetch brings the chunks of both requests. When it arrives, only one of them is open.
#[test]
fn chunks_that_were_fetched_along_are_kept() {
    let model = plane(Some(vec![4, 4]));
    let mut host = Host::new(&model, LIMITS);
    let [left, right] = [0, 1].map(|x| request([4, 4, 0], [1; 3], [0, 0, 0, 0, x]));
    host.reader.read(1, 0, left);
    host.reader.read(2, 0, right);
    host.work();
    host.answer(0);
    host.work();
    host.reader.cancel(1);
    host.finish();
    assert_eq!((host.fetches.len(), host.finished.len()), (2, 1), "the index and the chunks");
    let block = host.read(left).unwrap();
    check(&model, &model.samples(), host.reader.dataset().info(), left, &block);
    assert_eq!(host.fetches.len(), 2);
}

/// Two of them wait for the index of a shard, and one gives up.
#[test]
fn what_nobody_wants_any_more_is_not_fetched_after_the_index() {
    let mut host = Host::new(&plane(Some(vec![4, 4])), LIMITS);
    let [first, last] = [0, 3].map(|n| request([4, 4, 0], [1; 3], [0, 0, 0, n, n]));
    host.reader.read(1, 0, first);
    host.reader.read(2, 0, last);
    host.work();
    host.reader.cancel(1);
    host.finish();
    let samples: Vec<_> = host.fetches.iter().map(|fetch| fetch.samples).collect();
    assert_eq!(samples, [0, 256]);
    assert!(host.reader.queue.is_empty() && host.reader.loading.is_empty());
}

#[test]
fn cancelling_stops_only_what_nobody_else_needs() {
    let mut host = Host::new(&plane(None), ReaderLimits { fetches: 100, ..LIMITS });
    // The left half and the lower half share one quarter.
    host.reader.read(1, 0, request([5, 6, 0], [1; 3], [0; 5]));
    host.reader.read(2, 0, request([6, 5, 0], [1; 3], [0, 0, 0, 1, 0]));
    host.work();
    assert_eq!(host.waiting.len(), 12);
    host.reader.cancel(1);
    host.work();
    assert_eq!((host.waiting.len(), host.aborted.len()), (8, 4));
    // An answer that was already on its way does no harm.
    host.reader.fetched(host.aborted[0], Fetched::Absent);
    host.finish();
    assert_eq!(host.finished.len(), 1);
    assert_eq!(host.finished[0].0, 2);
}

/// The large request has asked for the same chunk before, as its last one.
#[test]
fn an_urgent_request_overtakes_a_large_one() {
    // Two answers were under way. In a shard its index comes first.
    for (shard, most) in [(None, 3), (Some(vec![2, 2]), 5)] {
        let mut host = Host::new(&plane(shard), ReaderLimits { fetches: 2, ..LIMITS });
        host.reader.read(1, 2, request(WHOLE, [1; 3], [0; 5]));
        host.work();
        host.reader.read(2, 0, request([4, 4, 0], [1; 3], [0, 0, 0, 3, 3]));
        let mut answers = 0;
        while host.finished.is_empty() {
            host.answer(0);
            host.work();
            answers += 1;
        }
        assert_eq!((host.finished[0].0, answers), (2, most));
        host.finish();
        assert_eq!(host.finished.len(), 2);
    }
}

/// Somebody who goes on waits for no more than arrives in a moment. Chunks have 512 bytes.
#[test]
fn what_can_wait_leaves_the_line_to_others() {
    let mut host = Host::new(&plane(None), LIMITS);
    host.reader.read(1, 2, request(WHOLE, [1; 3], [0; 5]));
    host.work();
    assert_eq!(host.waiting.len(), 4, "nobody knows the line yet, and this is little");
    // They share the line and come together, 2048 bytes in three seconds.
    for left in [3, 2, 1, 1] {
        host.answer_after(3000.0);
        assert_eq!(host.waiting.len(), left, "more than one takes longer than a moment");
    }
    host.answer(0);
    host.work();
    assert_eq!(host.waiting.len(), 1, "a cache says nothing about the line");
    let id = host.waiting[0].id;
    // At this pace 200 bytes come in a quarter of a second and until an answer begins.
    assert!(!host.reader.arriving(id, 300, None), "the rest still takes longer");
    assert!(host.reader.arriving(id, 330, None));
    assert!(!host.reader.arriving(id, 340, None), "that was so before");
    host.work();
    assert_eq!(host.waiting.len(), 2, "the line is never idle");
    assert!(!host.reader.arriving(id, 500, None), "nothing else may begin because of that");
    host.reader.read(2, 1, request([4, 4, 0], [1; 3], [0, 0, 0, 3, 3]));
    host.work();
    assert_eq!(host.waiting.len(), 3, "what somebody waits for goes at once");
    host.answer_after(10.0);
    assert_eq!(host.waiting.len(), 4, "a quick line brings more");
    host.finish();
    assert_eq!(host.finished.len(), 2);
}

/// Chunks have 512 bytes, but an answer is shorter if it is packed. If not, it may be longer.
#[test]
fn what_is_left_of_an_answer_counts_unpacked() {
    for (bytes, length, may_begin) in
        [(64, Some(128), false), (96, Some(128), true), (96, None, false), (600, None, true)]
    {
        let mut host = Host::new(&plane(None), LIMITS);
        host.reader.read(1, 2, request(WHOLE, [1; 3], [0; 5]));
        host.work();
        for _ in 0..4 {
            host.answer_after(3000.0);
        }
        // The next one may begin when 200 bytes are left.
        let id = host.waiting[0].id;
        assert_eq!(host.reader.arriving(id, bytes, length), may_begin, "{bytes} of {length:?}");
    }
}

/// Whatever came counts once, and only for answers that were on their way then.
#[test]
fn as_much_can_wait_as_the_line_brings_in_a_moment() {
    let mut host = Host::new(&plane(None), LIMITS);
    let tile = |x| request([4, 4, 0], [1; 3], [0, 0, 0, 0, x]);
    host.reader.read(1, 1, tile(0));
    host.work();
    host.reader.arriving(host.waiting[0].id, 256, None);
    host.reader.read(2, 1, tile(1));
    host.work();
    host.reader.arriving(host.waiting[0].id, 512, None);
    host.answer_after(1000.0);
    assert_eq!(host.reader.window, 154, "512 bytes in a second");
    host.reader.arriving(host.waiting[0].id, 512, None);
    host.answer_after(1000.0);
    assert_eq!(host.reader.window, 231, "768 bytes in a second");
}

/// It brings no samples. The chunks after it would come one by one if that counted as slow.
#[test]
fn an_index_does_not_tell_how_fast_the_line_is() {
    let mut host = Host::new(&plane(Some(vec![2, 2])), LIMITS);
    host.reader.read(1, 2, request(WHOLE, [1; 3], [0; 5]));
    host.work();
    while host.waiting.iter().any(is_index) {
        host.answer_after(50.0);
        assert_eq!(host.waiting.len(), 4);
    }
}

#[test]
fn a_withdrawn_request_is_not_answered() {
    let mut host = Host::new(&plane(None), LIMITS);
    host.reader.read(1, 0, request(WHOLE, [1; 3], [9; 5]));
    host.reader.cancel(1);
    host.finish();
    assert!(host.finished.is_empty());
}

fn read_with(change: impl Fn(&Fetch, Vec<u8>) -> Fetched, model: &Model) -> ReadError {
    let mut host = Host::new(model, LIMITS);
    host.reader.read(1, 0, request(WHOLE, [1; 3], [0; 5]));
    host.finish_with(change);
    host.block().unwrap_err()
}

#[test]
fn errors_say_what_happened() {
    let plain = plane(None);
    for failure in [Failure::Server, Failure::Offline, Failure::SignedOut] {
        let error = read_with(|_, _| Fetched::Failed(failure), &plain);
        assert_eq!(error.failure(), failure);
    }
    let error = read_with(|_, _| Fetched::Failed(Failure::Changed), &plain);
    assert!(error.to_string().starts_with("0/c/") && error.to_string().ends_with("loaded"));

    let damaged = |_: &Fetch, mut bytes: Vec<u8>| {
        bytes[3] ^= 1;
        Fetched::Bytes(bytes)
    };
    let error = read_with(damaged, &plain);
    assert!(matches!(&error, ReadError::Decode { error: DecodeError::Checksum, .. }), "{error}");
    assert_eq!(error.failure(), Failure::Damaged);

    let short = |_: &Fetch, bytes: Vec<u8>| Fetched::Bytes(bytes[..bytes.len() - 1].to_vec());
    let error = read_with(short, &plain);
    assert!(matches!(&error, ReadError::Decode { .. }), "{error}");
    let long = |fetch: &Fetch, _: Vec<u8>| {
        Fetched::Bytes(vec![0; usize::try_from(fetch.limit).unwrap() + 1])
    };
    let error = read_with(long, &plain);
    // Nobody tries to decode it.
    assert!(matches!(&error, ReadError::Load { failure: Failure::Damaged, .. }), "{error}");
}

fn is_index(fetch: &Fetch) -> bool {
    matches!(fetch.range, Some(ByteRange::Last { .. }))
}

/// A server that was ill for a while has sent it, and the browser has kept it.
#[test]
fn what_is_damaged_is_fetched_once_more_from_the_server_itself() {
    let sharded = Some(vec![4, 4]);
    // Of a shard its index is damaged, or all of its chunks.
    for (shard, hits_index, fetches) in
        [(None, false, 16 + 16), (sharded.clone(), true, 2 + 1), (sharded, false, 2 + 2)]
    {
        let model = plane(shard);
        let mut host = Host::new(&model, LIMITS);
        host.reader.read(1, 0, request(WHOLE, [1; 3], [0; 5]));
        host.finish_with(|fetch, mut bytes| {
            if !fetch.is_fresh && is_index(fetch) == hits_index {
                bytes.iter_mut().for_each(|byte| *byte ^= 1);
            }
            Fetched::Bytes(bytes)
        });
        let block = host.block().unwrap();
        check(&model, &model.samples(), host.reader.dataset().info(), block.request, &block);
        assert_eq!(host.fetches.len(), fetches);
    }
}

/// A server that says so may have been ill itself.
#[test]
fn what_the_server_calls_damaged_is_asked_for_once_more() {
    let model = plane(None);
    let whole = request(WHOLE, [1; 3], [0; 5]);
    for is_well in [true, false] {
        let mut host = Host::new(&model, LIMITS);
        host.reader.read(1, 0, whole);
        host.finish_with(|fetch, bytes| {
            let is_damaged = fetch.path == "0/c/1/1" && !(is_well && fetch.is_fresh);
            if is_damaged { Fetched::Failed(Failure::Damaged) } else { Fetched::Bytes(bytes) }
        });
        assert_eq!(host.block().is_ok(), is_well);
        let fresh: Vec<_> = host.fetches.iter().filter(|fetch| fetch.is_fresh).collect();
        assert_eq!((fresh.len(), &*fresh[0].path), (1, "0/c/1/1"));
    }
}

/// Two parts of a shard are on their way. What is wrong with one of them may be wrong with both.
#[test]
fn after_damage_nothing_is_used_that_was_on_its_way() {
    let mut host = Host::new(&plane(Some(vec![4, 4])), LIMITS);
    host.reader.gap = 0;
    for (job, n) in [(1, 0), (2, 3)] {
        host.reader.read(job, 0, request([4, 4, 0], [1; 3], [0, 0, 0, n, n]));
    }
    host.work();
    host.answer(0);
    host.work();
    let first = host.waiting.remove(0);
    host.reader.fetched(first.id, Fetched::Bytes(vec![0; 516]));
    host.finish();
    assert!(host.finished.len() == 2 && host.finished.iter().all(|(_, answer)| answer.is_ok()));
    assert_eq!(host.aborted.len(), 1);
    let fresh: Vec<_> = host.fetches.iter().map(|fetch| fetch.is_fresh).collect();
    assert_eq!(fresh, [false, false, false, true, true, true], "the index and both parts");
}

/// A browser goes on from there if it may use its cache.
#[test]
fn what_has_broken_off_is_no_reason_to_doubt() {
    let mut host = Host::new(&plane(None), LIMITS);
    let whole = request(WHOLE, [1; 3], [0; 5]);
    host.reader.read(1, 0, whole);
    host.finish_with(|_, _| Fetched::Failed(Failure::Server));
    assert_eq!(host.block().unwrap_err().failure(), Failure::Server);
    assert!(host.read(whole).is_ok());
    assert!(host.fetches.iter().all(|fetch| !fetch.is_fresh));
}

#[test]
fn a_shard_that_contradicts_itself_is_an_error() {
    let sharded = plane(Some(vec![4, 4]));
    // A chunk that the index promises must be there.
    let vanished = |fetch: &Fetch, bytes: Vec<u8>| match is_index(fetch) {
        true => Fetched::Bytes(bytes),
        false => Fetched::Absent,
    };
    assert_eq!(read_with(vanished, &sharded).failure(), Failure::Damaged);
    // A connection that ended early.
    let short = |_: &Fetch, bytes: Vec<u8>| Fetched::Bytes(bytes[..bytes.len() - 1].to_vec());
    assert_eq!(read_with(short, &sharded).failure(), Failure::Server);
    let greedy = |length: u64| {
        move |fetch: &Fetch, mut bytes: Vec<u8>| {
            assert!(fetch.limit <= bytes.len() as u64, "it must not be fetched");
            if is_index(fetch) {
                promise(&mut bytes, 0, length);
            }
            Fetched::Bytes(bytes)
        }
    };
    for length in [1 << 40, u64::MAX - 1] {
        let error = read_with(greedy(length), &sharded);
        assert!(matches!(&error, ReadError::Decode { .. }), "{error}");
    }
    let damaged = |_: &Fetch, mut bytes: Vec<u8>| {
        bytes[0] ^= 1;
        Fetched::Bytes(bytes)
    };
    let error = read_with(damaged, &sharded);
    assert_eq!(error.to_string(), "0/c/0/0: shard index data is damaged");
}

/// Changes an index so that it says a chunk has this length, with a correct checksum.
fn promise(index: &mut [u8], chunk: usize, length: u64) {
    index[16 * chunk + 8..][..8].copy_from_slice(&length.to_le_bytes());
    let end = index.len() - 4;
    let sum = crc32c(&index[..end]).to_le_bytes();
    index[end..].copy_from_slice(&sum);
}

#[test]
fn an_index_that_contradicts_itself_is_not_used_again() {
    let mut host = Host::new(&plane(Some(vec![4, 4])), LIMITS);
    let chunk = |x| request([4, 4, 0], [1; 3], [0, 0, 0, 0, x]);
    host.reader.read(1, 0, chunk(0));
    host.work();
    let fetch = host.waiting.remove(0);
    let mut index = cut(&host.store[&fetch.path], fetch.range);
    promise(&mut index, 0, 1 << 40);
    promise(&mut index, 1, 1 << 40);
    host.reader.fetched(fetch.id, Fetched::Bytes(index));
    // This one comes before the new index.
    host.reader.read(2, 0, chunk(1));
    host.finish();
    assert!(host.finished.iter().all(|(_, answer)| answer.is_ok()));
    assert_eq!(host.finished.len(), 2);
}

/// A shard of single samples: its index is far larger than its data.
fn wide_shards(shape: [u64; 2], shard: [u64; 2]) -> Host {
    let bytes = json!({"name": "bytes", "configuration": {"endian": "little"}});
    let codecs = json!([{"name": "sharding_indexed", "configuration": {
        "chunk_shape": [1, 1], "codecs": [bytes], "index_codecs": [bytes, {"name": "crc32c"}],
    }}]);
    let chunks = shard[0] * shard[1];
    let mut index: Vec<u8> =
        (0..chunks).flat_map(|place| [place, 1]).flat_map(u64::to_le_bytes).collect();
    index.extend(crc32c(&index).to_le_bytes());
    let object = [vec![7; usize::try_from(chunks).unwrap()], index].concat();
    let shards = positions(&[shape[0] / shard[0], shape[1] / shard[1]]);
    let store = shards.map(|at| (format!("0/c/{}/{}", at[0], at[1]), object.clone())).collect();
    Host::open(&array("uint8", shape, shard, &codecs), store, LIMITS)
}

fn indexes(host: &Host) -> usize {
    host.fetches.iter().filter(|fetch| is_index(fetch)).count()
}

#[test]
fn the_largest_index_there_may_be_is_fetched_once() {
    let mut host = wide_shards([1024, 1024], [1024, 1024]);
    for x in 0..3 {
        host.read(request([2, 2, 0], [1; 3], [0, 0, 0, 0, x])).unwrap();
    }
    assert_eq!(indexes(&host), 1);
}

/// The index of a shard is needed again while one of its chunks is still on its way.
#[test]
fn what_an_earlier_index_has_named_is_not_fetched_again() {
    // There is room for one index of this size.
    let mut host = wide_shards([1024, 2048], [1024, 1024]);
    let tile = |x| request([2, 2, 0], [1; 3], [0, 0, 0, 0, x]);
    host.reader.read(1, 0, tile(0));
    host.work();
    host.answer(0);
    host.work();
    for (job, x) in [(2, 256), (3, 1)] {
        host.reader.read(job, 0, tile(x));
        host.work();
        let index = host.waiting.iter().position(|fetch| fetch.limit > 1 << 20).unwrap();
        host.answer(index);
        host.work();
    }
    host.finish();
    assert_eq!((host.finished.len(), indexes(&host)), (3, 3));
    let starts_with = |byte: u64| {
        let is_it = |fetch: &&Fetch| {
            fetch.path == "0/c/0/0"
                && matches!(fetch.range, Some(ByteRange::From { offset, .. }) if offset == byte)
        };
        host.fetches.iter().filter(is_it).count()
    };
    // The first tile begins with the first byte, and the one beside it with the fifth.
    assert_eq!((starts_with(0), starts_with(4)), (1, 1));
}

#[test]
fn requests_outside_the_data_are_refused() {
    let mut host = Host::new(&plane(None), LIMITS);
    let mut outside = request(WHOLE, [1; 3], [0; 5]);
    outside.key.level = 1;
    assert_eq!(host.read(outside), Err(ReadError::Outside));
    assert_eq!(host.read(request(WHOLE, [1; 3], [0, 0, 0, 1, 0])), Err(ReadError::Outside));
    host.reader.probe(5, 0, uvec3(64, 0, 0), None, &[0]);
    host.reader.probe(6, 0, uvec3(0, 0, 0), None, &[1]);
    host.reader.measure(7, 1, 16, None);
    host.finish();
    assert!(host.finished.iter().all(|(_, answer)| *answer == Err(ReadError::Outside)));
    assert_eq!((host.finished.len(), host.fetches.len()), (3, 0));
}

/// A single chunk with the given bytes.
fn single(data_type: &str, shape: [u64; 2], bytes: Vec<u8>, ultra: serde_json::Value) -> Host {
    let codecs = json!([{"name": "bytes", "configuration": {"endian": "little"}}]);
    let mut document = array(data_type, shape, shape, &codecs);
    document.ultra = serde_json::from_value(ultra).unwrap();
    Host::open(&document, BTreeMap::from([("0/c/0/0".to_owned(), bytes)]), LIMITS)
}

/// One array of y and x, and how large the stored objects are.
fn array(
    data_type: &str,
    shape: [u64; 2],
    object: [u64; 2],
    codecs: &serde_json::Value,
) -> Document {
    let mut document = plane(None).document();
    let text = document.metadata.get_mut("0/zarr.json").unwrap();
    let mut array: serde_json::Value = serde_json::from_str(text).unwrap();
    array["data_type"] = json!(data_type);
    array["shape"] = json!(shape);
    array["chunk_grid"]["configuration"]["chunk_shape"] = json!(object);
    array["codecs"] = codecs.clone();
    *text = array.to_string();
    document
}

fn probed(host: &mut Host, x: u32) -> Value {
    host.reader.probe(3, 0, uvec3(x, 0, 0), None, &[0]);
    host.finish();
    match host.finished.pop() {
        Some((3, Ok(Answer::Values(values)))) => values[0].clone(),
        other => panic!("{other:?}"),
    }
}

/// Contract C25: a value that is read out is the stored one, with all its digits.
#[test]
fn values_are_read_out_exactly() {
    let numbers = [9_007_199_254_740_993_u64, u64::MAX];
    let bytes = numbers.iter().flat_map(|n| n.to_le_bytes()).collect();
    let mut host = single("uint64", [1, 2], bytes, json!({"channels": [{"slope": 2}]}));
    let value = probed(&mut host, 0);
    assert_eq!(value.code.as_deref(), Some("9007199254740993"), "not a double");
    assert_eq!(value.physical, Some(18_014_398_509_481_984.0));
    assert_eq!(probed(&mut host, 1).code.as_deref(), Some("18446744073709551615"));

    let bytes = [0.1_f32, f32::NAN].iter().flat_map(|n| n.to_le_bytes()).collect();
    let mut host = single("float32", [1, 2], bytes, json!({}));
    assert_eq!(probed(&mut host, 0).code.as_deref(), Some("0.1"));
    assert_eq!(probed(&mut host, 1), Value::default());
}

/// One question is answered as a whole. Channels that are asked for one by one do not depend on
/// each other.
#[test]
fn a_reading_fails_only_with_the_channels_that_it_asks_for() {
    let model = Model {
        axes: vec!['c', 'y', 'x'],
        shape: vec![3, 16, 16],
        chunk: vec![1, 16, 16],
        order: vec![0, 1, 2],
        ..plane(None)
    };
    let mut host = Host::new(&model, LIMITS);
    for (job, channels) in [(1, &[0, 1, 2][..]), (2, &[0]), (3, &[1]), (4, &[2])] {
        host.reader.probe(job, 0, uvec3(5, 3, 0), None, channels);
    }
    host.finish_with(|fetch, bytes| match fetch.path.as_str() {
        "0/c/1/0/0" => Fetched::Failed(Failure::Server),
        _ => Fetched::Bytes(bytes),
    });
    host.finished.sort_by_key(|(job, _)| *job);
    let is_ok: Vec<_> = host.finished.iter().map(|(_, answer)| answer.is_ok()).collect();
    assert_eq!(is_ok, [false, true, false, true]);
    assert_eq!(host.fetches.len(), 3, "each chunk once");
}

#[test]
fn samples_without_a_value_are_marked() {
    // GIS programs write the lowest number there is. -9999.1 has no exact form in 32 bits.
    let numbers = [1.5, f32::NAN, f32::INFINITY, -9999.1, -2.0, f32::MAX, f32::MIN];
    let bytes = numbers.iter().flat_map(|n: &f32| n.to_le_bytes()).collect();
    let mut host = single("float32", [1, 7], bytes, json!({"no_data": -9999.1}));
    let block = host.read(request([3, 0, 0], [1; 3], [0; 5])).unwrap();
    let stats = block.bricks[0].1;
    assert_eq!((stats.range, stats.has_missing), (Some((-2.0, 1.5)), true));
    let (samples, _) = block.data.as_chunks::<4>();
    let samples: Vec<f32> = samples.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let missing = f32::MAX;
    assert_eq!(samples[..7], [1.5, missing, missing, missing, -2.0, missing, missing]);
    let readings = [Some("1.5"), None, None, None, Some("-2"), None, None];
    for (x, expected) in (0..).zip(readings) {
        assert_eq!(probed(&mut host, x).code.as_deref(), expected, "a reading says the same");
    }

    let bytes = [-3.4e38_f64, 3.39e38, 1e300].iter().flat_map(|n| n.to_le_bytes()).collect();
    let mut host = single("float64", [1, 3], bytes, json!({}));
    let readings = [0, 1, 2].map(|x| probed(&mut host, x).physical);
    assert_eq!(readings, [None, Some(3.39e38), None], "nor what no brick can hold");

    // A tenth as a 16-bit float, and the text that names it among 32-bit floats.
    let bytes = [0x2e66_u16, 0x3c00].iter().flat_map(|n| n.to_le_bytes()).collect();
    let mut host = single("float16", [1, 2], bytes, json!({"no_data": 0.099_975_586}));
    let stats = host.read(request([3, 0, 0], [1; 3], [0; 5])).unwrap().bricks[0].1;
    assert_eq!((stats.range, stats.has_missing), (Some((1.0, 1.0)), true));
    assert_eq!(probed(&mut host, 0), Value::default(), "nor here");

    // -9999 becomes -10000 there.
    let bytes = [0xf0e2_u16, 0x3c00].iter().flat_map(|n| n.to_le_bytes()).collect();
    let mut host = single("float16", [1, 2], bytes, json!({"no_data": -9999}));
    let stats = host.read(request([3, 0, 0], [1; 3], [0; 5])).unwrap().bricks[0].1;
    assert_eq!((stats.range, stats.has_missing), (Some((1.0, 1.0)), true));
    assert_eq!(probed(&mut host, 0), Value::default(), "nor here");

    let bytes = [5_i16, -9, 7].iter().flat_map(|n| n.to_le_bytes()).collect();
    let mut host = single("int16", [1, 3], bytes, json!({"no_data": -9}));
    let stats = host.read(request([2, 0, 0], [1; 3], [0; 5])).unwrap().bricks[0].1;
    assert_eq!((stats.range, stats.has_missing), (Some((5.0, 7.0)), true));

    let bytes = [-9_i16; 3].iter().flat_map(|n| n.to_le_bytes()).collect();
    let mut host = single("int16", [1, 3], bytes, json!({"no_data": -9}));
    let block = host.read(request([2, 0, 0], [1; 3], [0; 5])).unwrap();
    assert_eq!((block.bricks[0].1.range, block.data.len()), (None, 0));
}

#[test]
fn wide_labels_stay_apart_and_never_become_nothing() {
    let numbers = [0_u64, 5, 1 << 32, 0xffff_ffff_ffff_ffff, u64::from(u32::MAX)];
    let bytes = numbers.iter().flat_map(|n| n.to_le_bytes()).collect();
    let mut host = single("uint64", [1, 5], bytes, json!({"semantics": "labels"}));
    let block = host.read(request([3, 0, 0], [1; 3], [0; 5])).unwrap();
    let (samples, _) = block.data.as_chunks::<4>();
    let samples: Vec<u32> = samples.iter().map(|b| u32::from_le_bytes(*b)).collect();
    assert_eq!(samples[..5], [0, 5, 1, 1, u32::MAX]);
}

/// Contract C16. The bricks have a label below 0 as the number with the same 32 bits.
#[test]
fn a_label_below_0_can_stand_for_no_data() {
    let labels = json!({"semantics": "labels", "no_data": -9999});
    let read = |numbers: [i32; 4]| {
        let bytes = numbers.iter().flat_map(|n| n.to_le_bytes()).collect();
        let mut host = single("int32", [1, 4], bytes, labels.clone());
        let block = host.read(request([3, 3, 3], [1; 3], [0; 5])).unwrap();
        let (_, stats) = &block.bricks[0];
        let cells = block.data.get(4 * 512..).and_then(|r| cells::read(VoxelType::U32, r, 0));
        let readings = [0, 1, 2, 3].map(|x| probed(&mut host, x).code);
        (stats.range, stats.has_missing, cells, readings.map(|code| code.is_some()))
    };
    let range = Some((0.0, 4_294_967_295.0));
    assert_eq!(
        read([0, 1, -9999, -1]),
        (range, true, Some((0.0, 255.0)), [true, true, false, true])
    );
    // Nothing but label 0, so a ray passes through.
    let zero = Some((0.0, 0.0));
    assert_eq!(read([0, -9999, 0, -9999]), (zero, true, zero, [true, false, true, false]));
    assert_eq!(read([-9999; 4]), (None, true, None, [false; 4]));
}

/// The bricks have one number for all missing labels, and none of the others takes it.
#[test]
fn wide_labels_are_missing_by_the_number_in_the_file() {
    for (data_type, no_data, numbers) in [
        // The two halves of -1 give label 1, and those of 2^32 - 1 are the 32 bits of -1.
        ("int64", json!(-1), [-1, 0, 1, 0xffff_ffff]),
        ("int64", json!(i64::MIN), [i64::MIN, 0, 1 << 31, 1]),
        ("int64", json!(3), [3, 0, -4, 1]),
        ("uint64", json!(1_u64 << 40), [1 << 40, 0, 256, 0xffff_ffff]),
        // The largest number of all.
        ("uint64", json!(u64::MAX), [-1, 0, 1, 0xffff_ffff]),
        ("uint64", json!(5), [5, 0, 1, 4 << 32 | 1]),
    ] {
        let facts = json!({"semantics": "labels", "no_data": no_data});
        let bytes = numbers.iter().flat_map(|n: &i64| n.to_le_bytes()).collect();
        let mut host = single(data_type, [1, 4], bytes, facts);
        let block = host.read(request([3, 0, 0], [1; 3], [0; 5])).unwrap();
        let (samples, _) = block.data.as_chunks::<4>();
        let [missing, nothing, others @ ..] =
            [0, 1, 2, 3].map(|x: usize| u32::from_le_bytes(samples[x]));
        assert_eq!(nothing, 0, "{data_type} {no_data}");
        assert!(missing != 0 && !others.contains(&missing), "{data_type} {no_data}: {others:?}");
        assert!(!others.contains(&0), "{data_type} {no_data}: {others:?}");
        let (low, high) = (0.0, f64::from(others[0].max(others[1])));
        let range = Some((low, high));
        let stats = BrickStats { range, has_missing: true, absent: false, parts: 0 };
        assert_eq!(block.bricks[0].1, stats, "{data_type} {no_data}");
        let is_known = [0, 1, 2, 3].map(|x| probed(&mut host, x).code.is_some());
        assert_eq!(is_known, [false, true, true, true], "{data_type} {no_data}");
    }
}

#[test]
fn a_histogram_looks_at_several_places() {
    // 40 slices, each in its own chunk, with their number as value.
    let model = Model {
        axes: vec!['z', 'y', 'x'],
        shape: vec![40, 20, 20],
        chunk: vec![1, 20, 20],
        data_type: "uint8",
        checksum: false,
        order: vec![0, 1, 2],
        ..plane(None)
    };
    let mut host = Host::new(&model, LIMITS);
    for (path, object) in &mut host.store {
        let slice: u8 = path.split('/').nth(2).unwrap().parse().unwrap();
        object.fill(slice);
    }
    for slice in 0..40_u8 {
        host.store.insert(format!("0/c/{slice}/0/0"), vec![slice; 400]);
    }
    let mut measure = |bins, range| {
        host.reader.measure(9, 0, bins, range);
        host.finish();
        let Some((9, Ok(Answer::Histogram(found)))) = host.finished.pop() else { panic!() };
        (found, host.fetches.len())
    };
    let (Some(all), fetches) = measure(64, None) else { panic!() };
    assert_eq!((fetches, all.counts.iter().sum::<u64>()), (24, 24 * 400));
    assert!(all.low < 3.0 && all.high > 36.0, "{all:?}");
    // Any part of it comes from the same samples.
    let (Some(part), fetches) = measure(2, Some(Window::new(10.0, 20.0))) else { panic!() };
    assert_eq!((fetches, part.low, part.high), (24, 10.0, 20.0));
    let count = part.counts.iter().sum::<u64>();
    assert!(count.is_multiple_of(400) && (2000..=2800).contains(&count), "{part:?}");
    assert_eq!(measure(2, Some(Window::new(20.0, 20.0))).0, None, "no room between the edges");
}

fn counted(host: &mut Host, bins: usize, range: Option<Window>) -> Vec<u64> {
    host.reader.measure(9, 0, bins, range);
    host.finish();
    match host.finished.pop() {
        Some((9, Ok(Answer::Histogram(Some(histogram))))) => histogram.counts,
        other => panic!("{other:?}"),
    }
}

/// The values decide which bin is the upper one, and they may fall while the codes rise.
#[test]
fn a_value_between_two_bins_belongs_to_the_upper_one() {
    let bytes = vec![0, 1, 2, 3, 4];
    for slope in [1.0, -1.0, -0.1_f64] {
        let ultra = json!({"channels": [{"slope": slope, "intercept": 0.5}]});
        let mut host = single("uint8", [1, 5], bytes.clone(), ultra);
        assert_eq!(counted(&mut host, 4, None), [1, 1, 1, 2], "{slope}");
        let ends = [0.0, 4.0].map(|code| slope * code + 0.5);
        let range = Window::new(ends[0].min(ends[1]), ends[0].max(ends[1]));
        assert_eq!(counted(&mut host, 4, Some(range)), [1, 1, 1, 2], "{slope}, with a range");
    }
}

/// The range of a contrast is asked for next. Many samples may have its largest value.
#[test]
fn a_range_holds_the_samples_at_its_ends() {
    let mut dice = Dice(5);
    let mut lost = 0;
    for _ in 0..500 {
        // As many programs store numbers with 16 bits.
        let [low, high] = [dice.within(-2000.0, 0.0), dice.within(1.0, 3000.0)];
        let sign = if dice.below(2) == 0 { 1.0 } else { -1.0 };
        let slope = sign * (high - low) / 65_535.0;
        let intercept = f64::midpoint(low, high) + slope / 2.0;
        let whole = [i16::MIN, 0, i16::MAX, i16::MAX].iter().flat_map(|code| code.to_le_bytes());
        let single_floats = [-0.1_f32, 0.3, 1.1, 1.1].iter().flat_map(|code| code.to_le_bytes());
        let ultra = json!({"channels": [{"slope": slope, "intercept": intercept}]});
        for (data_type, bytes, codes) in [
            ("int16", whole.collect(), [f64::from(i16::MIN), f64::from(i16::MAX)]),
            ("float32", single_floats.collect(), [f64::from(-0.1_f32), f64::from(1.1_f32)]),
        ] {
            let mut host = single(data_type, [1, 4], bytes, ultra.clone());
            let ends = codes.map(|code| slope * code + intercept);
            let back = ends.map(|value| (value - intercept) / slope);
            lost += u32::from(back[0] > codes[0] || back[1] < codes[1]);
            let range = Window::new(ends[0].min(ends[1]), ends[0].max(ends[1]));
            let expected = if slope > 0.0 { [1, 1, 2] } else { [2, 1, 1] };
            assert_eq!(counted(&mut host, 3, Some(range)), expected, "{data_type} {ultra}");
        }
    }
    assert!(lost > 100, "for {lost} of 1000 the way back ends beside the code");
}

/// What the browser asks for when a picture opens: one block at a time, all of it cached.
#[test]
fn small_pictures_are_read_from_memory_the_second_time() {
    let model = plane(None);
    let mut host = Host::new(&model, ReaderLimits { cache_bytes: 1 << 20, fetches: 6 });
    for _ in 0..2 {
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            // 32 × 32 samples need parts of 2 × 2 chunks of 16, which are used up.
            host.read(request([3, 3, 0], [1; 3], [0, 0, 0, y, x])).unwrap();
        }
    }
    assert_eq!(host.fetches.len(), 1, "four corners of one chunk");
}
