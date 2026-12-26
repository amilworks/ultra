# 11. Decoders without unsafe code

Accepted, 2026-12-22.

## Context

Zarr chunks come compressed with Blosc, Zstandard, gzip, zlib or LZ4, one alone or several
in a row. A decoder gets bytes from anywhere. It has to return the right samples or an
error, also when the browser's memory is full, and nobody should have to wait for it. We
measured the Rust crates and the C libraries in WASM, and tried them on 260,000 valid
streams and 19 million damaged ones. An independent check of the best ones followed.

## Decision

- **`blosc-decode` 0.3.1**, without its `simd` feature, decodes Zstandard, deflate and LZ4
  blocks. **`crc32fast`** checks gzip. In browsers neither has `unsafe` code.
- **Our own code** in `lens-data/src/codec` does the rest: the Blosc container, BloscLZ,
  both shuffles, the frames around deflate and LZ4, and CRC-32C.

It keeps these rules:

- The metadata alone decides how much memory a result may take. Between two codecs, the
  limit is the most that the remaining codecs can make of the final size. A file whose
  compressors could make more than 8 MiB for each other is refused when it is opened.
- Before memory is reserved, the stored bytes are asked how much they can stand for. A chunk
  that is too short for its content fails at once.
- What we cannot decode is refused by name, and when the file is opened if the metadata
  says so: Snappy, Blosc 2, filters, dictionaries.
- Bytes behind the end are an error. Only gzip may be filled up with zeros, and zlib may be
  followed by anything, because the libraries that people use allow it.
- All streams of a Blosc chunk together are not longer than the chunk. A writer puts every
  stream in once. Otherwise many small blocks could share one long stream: a chunk of 186 kB
  took 2.7 s that way, one of 133 kB up to 10 s, and the time grows with the square of the
  size.
- Working memory is kept from chunk to chunk, but not more than 16 MiB of it. Only results are
  reserved each time.

We read the parts of `blosc-decode` that we use, and found this:

- No `unsafe` (it is forbidden without `simd`), no build script, no dependency, no I/O.
- Its tables, 23 kB for Zstandard and 14 kB for deflate, are part of the values that we
  keep. Zstandard needs up to 131 kB more, and returns an error if it cannot have them.
- It checks the sizes in a frame against the room for the result before it writes. Its time
  is limited by the lengths of the input and the result. The slowest of the streams made to
  take long needed 0.24 µs for a byte of Zstandard, and 0.11 µs for a byte of deflate.
- Some thirty `assert!`, `unreachable!` and `unwrap` calls could panic, and so could every
  index. We found none that a file can reach, and the damaged streams did not either.
- It refuses zlib data that reaches back further than its header says. zlib does not mind,
  so we read that header ourselves. It accepts a few crafted Zstandard blocks that the C
  library refuses.

We compared the whole with the C libraries in `numcodecs` 0.17:

- It wrote 350,000 chunks with random settings. All came out right.
- With 400,000 damaged chunks, the two never returned different samples. We refuse one in a
  thousand that the C libraries accept, such as Blosc chunks that have lost their end.

## Consequences

- One core of an M4 Max decodes 0.7 to 2.4 GB/s of Zstandard in WASM, 0.4 to 2 of gzip, and
  0.7 to 4 of Blosc with Zstandard inside. Natively, the first two are a third faster.
- `blosc-decode` has one author, and was eight days old when we chose it, this version two
  days. That was an exception from our rule that a release waits for a week, made once and
  after reading it. We took it because it returns an error where others stop the module when
  memory is full, has no `unsafe` and no dependencies. Speed and size did not decide. It is
  pinned. Read what has changed before you raise it. Only `zstd.rs`, `deflate.rs`, `lz4.rs`
  and the tables in `mod.rs` know it.
- One author can also take a crate away that few others use. Nobody could build the modules then.
  So `engine/vendor/` keeps `blosc-decode` as crates.io hands it out. Cargo does not use it, and
  `cargo xtask check` compares it with `Cargo.lock`. If the crate is gone, or needs a repair that
  its author does not make:
  1. `tar -xzf vendor/blosc-decode-0.3.1.crate -C vendor`
  2. In `engine/Cargo.toml`, add `exclude = ["vendor"]` to `[workspace]`, and
     `blosc-decode = { path = "vendor/blosc-decode-0.3.1" }` under `[patch.crates-io]`.
  3. Take its name out of `KEPT` in `xtask/src/kept.rs`, delete the packed file, and run
     `cargo xtask build-wasm`.
- If it has to go, `zrip-decode` 0.8.27, `zlib-rs` 0.6.10 and `lz4_flex` 0.14.2 can take
  its place. They went through the same tests. They add 34 kB and are slower with labels
  and LZ4. The first two stop the module when memory is full, and LZ4 blocks need a limit
  of 16 MB.
- Outside of WASM, calling vector instructions is `unsafe`. There the shuffles are plain
  loops, which the compiler vectorises. Numbers of any size come out at 6 GB/s or more. The
  code for browsers is tested natively all the same, with plain functions in the place of the
  instructions.
- Damage can go unnoticed. LZ4, Blosc and the Zstandard chunks of `numcodecs` have no
  checksum. About every second damaged chunk of LZ4 or Blosc looked fine in the test. Only
  gzip, zlib and the `crc32c` codec of Zarr can tell.
- `tests/fixtures/make.py` writes chunks and stores with the libraries that people use. A
  new codec needs an entry there.

## Alternatives

*The browser's `DecompressionStream`* is as fast in Chrome, but knows only deflate, works
asynchronously, and refuses gzip files with several members. *Zstandard in C* needs a
second compiler and is not faster. *`ruzstd`* takes four times as long and accepts broken
frames. *`structured-zstd`* adds 139 kB. *The Blosc container of `blosc-decode`* accepts
broken chunks that c-blosc refuses, and would tie everything to one crate. *Its `simd`
feature* is 6 % faster and has 82 blocks of `unsafe`.
