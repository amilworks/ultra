# 7. A small Zarr reader of our own

Accepted, 2026-12-22. [Decision 11](0011-decoders.md) says which decoders it uses.

## Context

The browser has to read the OME-Zarr stores that people have: Zarr 2 and 3, OME-Zarr 0.4 to
0.6, sharded or not, compressed with Blosc, Zstandard, LZ4 or Deflate.

## Decision

`lens-data` parses the metadata and decodes chunks itself. It never fetches: it says which
byte ranges it needs and is given bytes. Decompression uses small, maintained Rust crates.
The judge of our reader is what others have written: the tests read stores and chunks from
`zarr-python` and `numcodecs`, from old and new versions of both.

## Consequences

- The data worker's module stays small, and one piece of code owns priorities and
  cancelling.
- Memory is limited everywhere: sizes in a file are checked before anything is reserved.
- We maintain about 3,000 lines that a library could have given us.

## Alternatives

*`zarrs` in the browser* brings a thread pool, a store layer and an unoptimised Blosc on the
one platform where speed matters most. *zarrita.js* works in JavaScript and would put the
rules for units, transforms and types into a second language.
