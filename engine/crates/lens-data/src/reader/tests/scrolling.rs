//! What is fetched while somebody scrolls through chunks that are many slices deep.

use super::*;

/// Chunks side by side, of which every slice needs all.
const CHUNKS: u32 = 10;
/// Samples of a chunk along z, y and x, two bytes each.
const CHUNK: [usize; 3] = [32, 16, 16];
const PLAIN: usize = 32 * 16 * 16 * 2;

/// A volume of two layers of chunks, and its bytes.
fn volume(codec: Option<&str>, chunk: &[u8], cache_bytes: usize) -> Host {
    let mut codecs = vec![json!({"name": "bytes", "configuration": {"endian": "little"}})];
    codecs.extend(codec.map(|name| json!({"name": name, "configuration": {}})));
    let array = json!({
        "zarr_format": 3, "node_type": "array", "data_type": "uint16", "fill_value": 0,
        "shape": [2 * CHUNK[0], CHUNK[1], CHUNK[2] * CHUNKS as usize], "codecs": codecs,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": CHUNK}},
        "chunk_key_encoding": {"name": "default"},
    });
    let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
        "multiscales": [{"axes": [{"name": "z"}, {"name": "y"}, {"name": "x"}],
                         "datasets": [{"path": "0"}]}],
    }}});
    let document = json!({
        "format": "ultra-lens", "version": 1, "store": "s/",
        "metadata": {"zarr.json": group.to_string(), "0/zarr.json": array.to_string()},
    });
    let paths = (0..2).flat_map(|z| (0..CHUNKS).map(move |x| format!("0/c/{z}/0/{x}")));
    let store = paths.map(|path| (path, chunk.to_vec())).collect();
    let limits = ReaderLimits { cache_bytes, fetches: 4 };
    Host::open(&serde_json::from_value(document).unwrap(), store, limits)
}

/// A chunk in the format of zstd: `size` bytes as they are, and then one byte many times.
fn compressed(size: usize) -> Vec<u8> {
    let block = |is_repeated: bool, size: usize| {
        // The last block is the one that repeats a byte.
        let header = if is_repeated { 0b011 } else { 0b000 } | size << 3;
        u32::try_from(header).unwrap().to_le_bytes()[..3].to_vec()
    };
    let plain = u32::try_from(PLAIN).unwrap().to_le_bytes();
    let frame = [vec![0x28, 0xb5, 0x2f, 0xfd, 0xa0], plain.to_vec()].concat();
    [frame, block(false, size), vec![9; size], block(true, PLAIN - size), vec![7]].concat()
}

/// Eight slices of one chunk.
fn block([z, x]: [u32; 2]) -> BlockRequest {
    request([4, 4, 0], [1, 1, 8], [0, 0, z, 0, x])
}

/// Goes through all slices, with two requests at a time. Returns how often each chunk was
/// fetched and decoded on average.
fn scroll(host: &mut Host) -> [f64; 2] {
    let blocks = (0..8).flat_map(|z| (0..CHUNKS).map(move |x| block([z, x])));
    for (job, block) in blocks.enumerate() {
        host.reader.read(job as u64, 0, block);
        host.work();
        while host.finished.len() < job {
            host.answer(0);
            host.work();
        }
    }
    host.finish();
    assert!(host.finished.iter().all(|(_, answer)| answer.is_ok()));
    [host.fetches.len(), host.decoded].map(|n| num::count(n as u64) / f64::from(2 * CHUNKS))
}

/// Decoded, a layer of chunks is twice as large as the memory. Four times in a row it is
/// needed.
#[test]
fn compressed_chunks_are_fetched_once() {
    let mut host = volume(Some("zstd"), &compressed(PLAIN / 4), PLAIN * 5);
    let [fetched, decoded] = scroll(&mut host);
    assert!((fetched - 1.0).abs() < 1e-9, "{fetched} times");
    assert!(decoded <= 4.0, "{decoded} times");
}

/// Nothing is gained by keeping these in the form in which they are stored. There is room
/// for eight of the ten in a layer.
#[test]
fn chunks_that_have_no_room_do_not_push_out_all_others() {
    for (codec, chunk) in [(None, vec![1; PLAIN]), (Some("zstd"), compressed(PLAIN - 9))] {
        let [fetched, _] = scroll(&mut volume(codec, &chunk, PLAIN * 17 / 2));
        // The ten once, and three times the two for which there is no room.
        assert!((fetched - 1.6).abs() < 1e-9, "{fetched} times");
    }
}

#[test]
fn what_has_arrived_is_not_fetched_again() {
    let mut host = volume(Some("zstd"), &compressed(PLAIN / 4), 1 << 20);
    host.reader.read(1, 0, block([0, 0]));
    host.work();
    host.answer(0);
    // It was not needed any more, before anybody looked at it. Then it was.
    host.reader.cancel(1);
    host.read(block([0, 0])).unwrap();
    assert_eq!(host.fetches.len(), 1);
}

#[test]
fn what_is_damaged_is_fetched_again() {
    let mut host = volume(Some("zstd"), &compressed(PLAIN / 4), 1 << 20);
    let put_aside = |host: &mut Host| {
        host.reader.read(1, 0, block([0, 0]));
        host.work();
        let fetch = host.waiting.remove(0);
        host.reader.fetched(fetch.id, Fetched::Bytes(vec![0; 99]));
        // Nobody has looked at it yet.
        host.reader.cancel(1);
    };
    put_aside(&mut host);
    // Now somebody does, and the server itself has nothing better. That is not put aside.
    put_aside(&mut host);
    host.read(block([0, 0])).unwrap();
    assert_eq!(host.fetches.len(), 3);
}

/// A server cuts everything short, and is well again by the time somebody presses the button.
#[test]
fn one_more_try_is_enough_once_the_server_is_well() {
    let mut host = volume(Some("zstd"), &compressed(PLAIN / 4), 1 << 20);
    let wide = request([4, 4, 0], [4, 1, 8], [0; 5]);
    host.reader.read(1, 0, wide);
    host.work();
    while !host.waiting.is_empty() {
        for fetch in std::mem::take(&mut host.waiting) {
            host.reader.fetched(fetch.id, Fetched::Bytes(vec![0; 99]));
        }
        host.work();
    }
    assert_eq!(host.block().unwrap_err().failure(), Failure::Damaged);
    assert_eq!(host.fetches.len(), 2 * 4, "each of them twice");
    host.read(wide).unwrap();
}
