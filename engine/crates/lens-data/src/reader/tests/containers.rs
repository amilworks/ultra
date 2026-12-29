//! What is fetched of chunks that are read in pieces.

use super::*;

/// Two chunks of 32 slices. A slice has 32 × 32 samples of two bytes, and every block of a
/// chunk holds two slices, as a piece does.
fn stack(block: usize) -> Model {
    let blocks =
        Written { block, stated: 2 * SLICE, is_shuffled: true, is_plain: false, piece: 4096 };
    Model {
        axes: vec!['z', 'y', 'x'],
        shape: vec![64, 32, 32],
        chunk: vec![32, 32, 32],
        shard: None,
        order: vec![0, 1, 2],
        checksum: false,
        blocks: Some(blocks),
        ..plane(None)
    }
}

/// Bytes in a slice.
const SLICE: usize = 32 * 32 * 2;
/// The beginning of a chunk, with the places of 16 blocks.
const TABLE: Option<ByteRange> = Some(ByteRange::First { most: 16 + 4 * 16 });

fn slice(z: u32) -> BlockRequest {
    request([5, 5, 0], [1; 3], [0, 0, z, 0, 0])
}

/// All of a chunk.
fn volume(z: u32) -> BlockRequest {
    request([5, 5, 5], [1; 3], [0, 0, z, 0, 0])
}

/// What was fetched since the last time.
fn fetched(host: &mut Host) -> Vec<Option<ByteRange>> {
    std::mem::take(&mut host.fetches).into_iter().map(|fetch| fetch.range).collect()
}

fn is_part(range: &Option<ByteRange>, blocks: u64) -> bool {
    // Each block is one stream, and four bytes say how long it is.
    matches!(range, Some(ByteRange::From { length, .. }) if *length == blocks * (4096 + 4))
}

/// Reads a block and checks every sample.
fn read(host: &mut Host, model: &Model, request: BlockRequest) {
    let block = host.read(request).unwrap();
    check(model, &model.samples(), host.reader.dataset().info(), request, &block);
}

#[test]
fn a_slice_brings_the_blocks_that_hold_it() {
    let model = stack(4096);
    let mut host = Host::new(&model, LIMITS);
    read(&mut host, &model, slice(4));
    let samples: Vec<_> = host.fetches.iter().map(|fetch| fetch.samples).collect();
    assert_eq!(samples, [0, 2 * 32 * 32], "a table has none");
    let ranges = fetched(&mut host);
    assert_eq!(ranges.len(), 2, "{ranges:?}");
    assert!(ranges[0] == TABLE && is_part(&ranges[1], 1), "{ranges:?}");
    // The other slice in the same block is here, and where the next one is.
    read(&mut host, &model, slice(5));
    assert_eq!(fetched(&mut host), []);
    read(&mut host, &model, slice(6));
    let ranges = fetched(&mut host);
    assert!(ranges.len() == 1 && is_part(&ranges[0], 1), "{ranges:?}");
}

/// However many blocks a piece has.
#[test]
fn every_piece_counts_once() {
    for block in [512, 2048] {
        let mut host = Host::new(&stack(block), LIMITS);
        host.read(slice(4)).unwrap();
        let samples: u64 = host.fetches.iter().map(|fetch| fetch.samples).sum();
        assert_eq!(samples, 2 * 32 * 32);
    }
}

/// From half of it on.
#[test]
fn a_volume_brings_whole_chunks() {
    let model = stack(4096);
    let mut host = Host::new(&model, ReaderLimits { cache_bytes: 1 << 20, ..LIMITS });
    let half = request([5, 5, 4], [1; 3], [0; 5]);
    read(&mut host, &model, half);
    let samples: Vec<_> = host.fetches.iter().map(|fetch| fetch.samples).collect();
    assert_eq!(samples, [32 * 32 * 32]);
    assert_eq!(fetched(&mut host), [None]);
    // What has come along is kept.
    for z in 16..32 {
        read(&mut host, &model, slice(z));
    }
    assert_eq!(fetched(&mut host), []);
    let less = request([5, 5, 3], [1; 3], [0, 0, 4, 0, 0]);
    read(&mut host, &model, less);
    assert_eq!(fetched(&mut host)[0], TABLE);
}

#[test]
fn whoever_is_in_a_hurry_does_not_wait_for_a_whole_chunk() {
    let model = stack(4096);
    let mut host = Host::new(&model, LIMITS);
    host.reader.read(1, 2, volume(0));
    host.work();
    host.reader.read(2, 1, slice(4));
    host.work();
    assert_eq!(fetched(&mut host), [None, TABLE]);
    host.answer(1);
    host.work();
    let ranges = fetched(&mut host);
    assert!(ranges.len() == 1 && is_part(&ranges[0], 1), "{ranges:?}");
    host.answer(1);
    host.work();
    assert_eq!(host.finished.pop().map(|(job, _)| job), Some(2));
    // Whoever is not waits for what is on its way.
    host.reader.read(3, 2, slice(20));
    host.finish();
    assert_eq!((host.finished.len(), fetched(&mut host).len()), (2, 0));
}

/// Neighbours are asked for ahead, and lie next to each other in the file.
#[test]
fn what_is_urgent_does_not_travel_with_its_neighbours() {
    let model = stack(4096);
    let mut host = Host::new(&model, LIMITS);
    for (job, rank, z) in [(1, 3, 2), (2, 3, 6), (3, 0, 4)] {
        host.reader.read(job, rank, slice(z));
        host.work();
    }
    assert_eq!(fetched(&mut host), [TABLE], "all three wait for it");
    host.answer(0);
    host.work();
    let ranges = fetched(&mut host);
    assert!(ranges.len() == 2 && is_part(&ranges[0], 1), "{ranges:?}");
    host.answer(0);
    host.work();
    assert_eq!(host.finished.pop().map(|(job, _)| job), Some(3));
}

#[test]
fn what_has_come_with_the_whole_chunk_is_not_awaited_any_more() {
    let model = stack(4096);
    let mut host = Host::new(&model, LIMITS);
    host.reader.read(1, 0, slice(4));
    host.work();
    host.answer(0);
    // Its blocks are on their way.
    host.work();
    let blocks = host.waiting[0].id;
    host.reader.read(2, 0, volume(0));
    host.work();
    host.answer(1);
    host.work();
    assert_eq!((host.finished.len(), host.waiting.len()), (2, 0));
    assert_eq!(host.aborted, [blocks]);
}

/// One fetch may bring parts of two pieces. If the first is not wanted any more, the fetch goes
/// on for the second, and what it brings of the first is not all that there is.
#[test]
fn a_part_from_an_earlier_request_is_not_taken_for_a_whole_piece() {
    let model = stack(SLICE);
    let blocks = model.blocks.map(|blocks| Written { stated: SLICE, ..blocks });
    let model = Model { blocks, ..model };
    let mut cases = 0;
    for (first, second) in (1..16).flat_map(|a| (1..16).map(move |b| (a, b))) {
        let mut host = Host::new(&model, LIMITS);
        host.reader.gap = 0;
        host.reader.read(1, 0, slice(2 * first));
        host.reader.read(2, 0, slice(2 * second));
        host.work();
        // Both wait for the table, and are asked for together.
        host.answer(0);
        host.work();
        host.reader.cancel(1);
        host.work();
        let bytes: u64 = host.waiting.iter().map(|fetch| fetch.limit).sum();
        if host.aborted.is_empty() || bytes == 2 * (SLICE as u64 + 4) {
            // They have nothing in common.
            continue;
        }
        host.reader.read(3, 0, volume(0));
        host.finish();
        let answers = std::mem::take(&mut host.finished);
        assert_eq!(answers.len(), 2);
        for ((_, answer), request) in answers.into_iter().zip([slice(2 * second), volume(0)]) {
            let Ok(Answer::Block(block)) = answer else { panic!("{first} {second} {answer:?}") };
            check(&model, &model.samples(), host.reader.dataset().info(), request, &block);
        }
        cases += 1;
        if cases == 3 {
            return;
        }
    }
    panic!("{cases} cases");
}

/// The settings of a file may be wrong about the blocks. Its first chunk tells.
#[test]
fn blocks_of_another_size_are_noticed_once() {
    // Many small ones: the table is longer.
    let model = stack(1024);
    let mut host = Host::new(&model, LIMITS);
    read(&mut host, &model, slice(4));
    let ranges = fetched(&mut host);
    let longer = Some(ByteRange::First { most: 16 + 4 * 64 });
    assert_eq!((ranges.len(), ranges[0], ranges[1]), (3, TABLE, longer));
    read(&mut host, &model, slice(40));
    let ranges = fetched(&mut host);
    assert_eq!((ranges.len(), ranges[0]), (2, longer));

    // Blocks that hold a few pieces can be read.
    let model = stack(16 << 10);
    let mut host = Host::new(&model, LIMITS);
    read(&mut host, &model, slice(4));
    let ranges = fetched(&mut host);
    assert_eq!(ranges.len(), 2);
    let one = (16 << 10) + 4;
    assert!(matches!(ranges[1], Some(ByteRange::From { length, .. }) if length == one));

    // With only one or two there is nothing to gain.
    for block in [32 << 10, 64 << 10] {
        let model = stack(block);
        let mut host = Host::new(&model, LIMITS);
        read(&mut host, &model, slice(4));
        assert_eq!(fetched(&mut host), [TABLE, None]);
        read(&mut host, &model, slice(40));
        assert_eq!(fetched(&mut host), [None]);
    }
}

/// All 16 pieces of a chunk are in one block.
#[test]
fn a_block_is_decoded_once_for_all_that_is_in_it() {
    let mut host = Host::new(&stack(64 << 10), LIMITS);
    host.reader.read(1, 0, volume(0));
    let Progress::Event(Event::Fetch(fetch)) = host.reader.poll() else { panic!("no fetch") };
    host.waiting.push(fetch);
    host.answer(0);
    // The first piece. If the others decoded the block again, they would not see this.
    assert!(matches!(host.reader.poll(), Progress::Working));
    host.reader.last.as_mut().unwrap()[1] = Bytes::new(vec![9; 64 << 10]);
    host.work();
    let Some((1, Ok(Answer::Block(block)))) = host.finished.pop() else { panic!("no block") };
    assert!(block.data[2 * SLICE..32 * SLICE].iter().all(|&byte| byte == 9));
    assert!(host.reader.last.is_none(), "it is not kept for longer");
}

/// The bytes in which we look for the table hold two blocks that are nothing but zeros.
#[test]
fn a_chunk_with_nothing_in_it_arrives_with_its_table() {
    let block = 32_u32 << 10;
    let zeros = {
        let header = [0x28, 0xb5, 0x2f, 0xfd, 0xa0];
        let repeated = (block << 3 | 0b011).to_le_bytes();
        [&header[..], &block.to_le_bytes(), &repeated[..3], &[0]].concat()
    };
    let positions = [0, 4 + zeros.len()];
    let zstd = 4 << 5 | 0x10;
    let chunk = blosc(zstd, 2, [64 << 10, 32 << 10], &positions, &[&zeros, &zeros]);
    assert!(chunk.len() < 80);
    let mut host = Host::new(&stack(4096), LIMITS);
    host.store.insert("0/c/0/0/0".to_owned(), chunk);
    for z in [4, 20, 31] {
        let block = host.read(slice(z)).unwrap();
        assert_eq!(block.bricks[0].1.range, Some((0.0, 0.0)));
    }
    assert_eq!(fetched(&mut host), [TABLE]);
}

/// Reads a slice from a server that changes the answers.
fn slice_with(block: usize, change: impl Fn(&Fetch, Vec<u8>) -> Fetched) -> ReadError {
    let mut host = Host::new(&stack(block), LIMITS);
    host.reader.read(1, 0, slice(4));
    host.finish_with(change);
    host.block().unwrap_err()
}

#[test]
fn a_chunk_that_contradicts_itself_is_an_error() {
    let with_table = |change: fn(&mut Vec<u8>)| {
        slice_with(4096, |fetch, mut bytes| {
            assert_eq!(fetch.range, TABLE, "nothing else may be fetched");
            change(&mut bytes);
            Fetched::Bytes(bytes)
        })
    };
    let error = with_table(|bytes| bytes[4..8].copy_from_slice(&65_534_u32.to_le_bytes()));
    let sizes = DecodeError::Size { expected: 65_536, found: 65_534 };
    assert!(matches!(&error, ReadError::Decode { error, .. } if *error == sizes), "{error}");
    let error = with_table(|bytes| bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes()));
    assert!(matches!(&error, ReadError::Decode { error: DecodeError::TooLarge, .. }), "{error}");
    let error = with_table(|bytes| bytes.copy_within(16..20, 20));
    assert_eq!(error.to_string(), "0/c/0/0/0: Blosc data is damaged");

    // What the table promises must be there.
    let error = slice_with(4096, |fetch, bytes| match fetch.range == TABLE {
        true => Fetched::Bytes(bytes),
        false => Fetched::Absent,
    });
    assert_eq!(error.failure(), Failure::Damaged);
    // Connections that ended early. In the last case all of the table was there: larger blocks
    // than expected need fewer places.
    for (block, hits_table) in [(4096, true), (4096, false), (16 << 10, true)] {
        let error = slice_with(block, |fetch, mut bytes| {
            if matches!(fetch.range, Some(ByteRange::First { .. })) == hits_table {
                bytes.pop();
            }
            Fetched::Bytes(bytes)
        });
        assert_eq!(error.failure(), Failure::Server);
    }
}

/// Somebody looks ahead, and then goes there.
#[test]
fn a_whole_chunk_on_its_way_becomes_more_urgent() {
    let mut host = Host::new(&stack(4096), LIMITS);
    host.reader.read(1, 3, volume(0));
    host.work();
    assert_eq!(fetched(&mut host), [None]);
    host.reader.read(2, 0, volume(0));
    // This one is in less of a hurry, so the whole chunk comes soon enough for it.
    host.reader.read(3, 1, slice(4));
    host.finish();
    assert_eq!(host.finished.len(), 3);
    assert_eq!(fetched(&mut host), []);
}

/// It has no checksum. If a piece is damaged, its table may be the reason.
#[test]
fn after_damage_the_table_is_fetched_again() {
    let model = stack(4096);
    let mut host = Host::new(&model, LIMITS);
    host.reader.read(1, 0, slice(4));
    host.finish_with(|fetch, mut bytes| {
        if fetch.range == TABLE && !fetch.is_fresh {
            // Every block begins a little later.
            for place in bytes[16..].as_chunks_mut().0 {
                *place = (u32::from_le_bytes(*place) + 4).to_le_bytes();
            }
        }
        Fetched::Bytes(bytes)
    });
    let block = host.block().unwrap();
    check(&model, &model.samples(), host.reader.dataset().info(), block.request, &block);
    let fetches: Vec<_> =
        host.fetches.iter().map(|fetch| (fetch.range == TABLE, fetch.is_fresh)).collect();
    assert_eq!(fetches, [(true, false), (false, false), (true, true), (false, true)]);
}

/// All of it is there, so nothing says that the browser has kept something else.
#[test]
fn a_whole_chunk_that_is_damaged_is_fetched_once_more() {
    let model = stack(4096);
    let mut host = Host::new(&model, LIMITS);
    let half = request([5, 5, 4], [1; 3], [0; 5]);
    host.reader.read(1, 3, volume(0));
    host.reader.read(2, 0, half);
    host.work();
    let whole = host.waiting.remove(0);
    host.reader.fetched(whole.id, Fetched::Bytes(vec![b'<'; 500]));
    // It is as urgent as before. So whoever is in less of a hurry waits for it, too.
    host.reader.read(3, 1, slice(4));
    host.finish();
    for (_, answer) in std::mem::take(&mut host.finished) {
        let Ok(Answer::Block(block)) = answer else { panic!("{answer:?}") };
        check(&model, &model.samples(), host.reader.dataset().info(), block.request, &block);
    }
    let fresh: Vec<_> = host.fetches.iter().map(|fetch| fetch.is_fresh).collect();
    assert_eq!((fetched(&mut host), fresh), (vec![None, None], vec![false, true]));
}
