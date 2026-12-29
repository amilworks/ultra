# 16. Large chunks are read in pieces

Accepted, 2026-12-22

## Context

One slice needs all chunks that it touches. Many files have dozens of slices or time points in
each of them, because a program has chosen the chunks by their size alone. One slice of a stack
with four channels was then 23 MB, or four seconds at 50 Mbit/s, of which it needed a sixteenth.
The previous viewer did not have this problem: its server read the chunks and sent a picture.

Most of these files are compressed with Blosc. It cuts a chunk into blocks of 32 KiB to 1 MiB,
compresses each of them alone, and begins with a table that says where they are.

## Decision

- Such a chunk is a [container](../../crates/lens-data/src/container.rs), read like a shard:
  first the table, then the blocks that hold what is asked for. For everybody but the reader,
  its pieces are the chunks of the file.
- A chunk is cut along depth, time and the channels, but never within a slice. A piece has at
  least 256 KiB of plain bytes, and as much as a block. A chunk is left whole if it is smaller
  than 2 MiB or would give fewer than three pieces.
- If at least half of the pieces are wanted, the whole chunk is fetched at once.
- Blocks that lie close together are fetched with one request, but only if they are equally
  urgent. Writers with several threads store them in any order, so neighbours in the picture
  need not be neighbours in the file.
- How large the blocks are is calculated from the settings of the array, as c-blosc does. If a
  table says something else, the reader goes by that from then on.

## Consequences

- At 50 Mbit/s with 20 ms, the first slice of that stack is exact after 1.1 s instead of 3.9 s.
  In a stack with 64 slices per chunk it takes 0.5 s, and in a time series whose chunks hold
  three pictures of 1848 × 1248 samples 1.2 s.
- The first slice from a container takes one more round trip, for the table. Tables are kept.
- Somebody who looks at everything sends more requests: 2 to 8% more time in simulated sessions.
- The server has to answer requests for a range. It does so for shards already.
- Chunks that are compressed as a whole, with plain Zstandard or gzip, cannot be cut. There the
  first slice still waits for all of the chunk.

## Alternatives

*The server cuts the chunks* and sends slices. That is a second format, computed for every
visitor, where a stored file can be sent as it is ([ADR 6](0006-ome-zarr-is-the-wire-format.md)).
*Pieces of 128 KiB* are a little faster for the first slice, and slower for everything after it.
*Pieces smaller than a block* would decode the same block several times.
