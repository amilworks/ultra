# 15. As much is on its way as the line needs

Accepted, 2026-12-22

## Context

A view may need hundreds of chunks. If all of them are requested at once, they arrive side by
side: on a slow line nothing is complete for seconds, and what becomes urgent meanwhile waits
behind what nobody looks at any more. That may be the next slice, another file, or a request of
the app that has nothing to do with the picture. If too few are requested, a fast line to a
distant server is idle most of the time. Nobody tells us how fast the line is or how far away
the server is.

## Decision

- As much is on its way as arrives in a quarter of a second, and in the time that a request
  takes to the server and back. The [loader](../../crates/lens-plan/src/loading.rs) measures
  both.
- The host says for each block how many samples the server has sent for it, and how long the
  server took to begin. What the browser had kept from an earlier visit does not count as sent.
  Counting it would make every line look like the fastest one.
- Sizes are those of the decoded samples inside the picture. Nothing else is known before an
  answer arrives, and the padding of chunks at the edge hardly takes any room in a compressed
  file. A block that is cut from chunks on their way costs only what these do not bring.
- The next request leaves a moment before the line would be idle, so that its answer begins
  when the last one ends. A block that is cut from many chunks waits until the line is free,
  because its answers would take the line from those that are nearly complete.
- The first parts of a picture wait neither for each other nor for a large block, and little
  else travels beside them. With several viewports, only those of the slice with the least to load
  are requested all at once. The others come in portions of four times what is otherwise on its
  way, or somebody who goes on in that one would wait for a whole volume. In number and in
  memory, first parts count only among themselves.
- A first part that the server has to compute from a stack leaves the line idle until then. However
  many of them there are, other first parts do not wait for them, nor do the details of a slice or
  the next steps of a view that plays. These have a quarter of what is otherwise on its way, and at
  least one request. But all of it is read from the same disk, and every viewport waits for its
  first parts. So with `n` viewports, details for which the server reads more than `1 / (n + 1)` of
  what it reads for the first parts come after these. For a slice across x it reads whole rows,
  however little of them it sends.
- The server computes smaller levels in boxes that hold 32 slices of most stacks. A slice of level 0
  may be less to load than its part of these boxes, and is shown instead. But whoever goes from
  slice to slice needs the next ones, too. If they are at the next one before level 0 can be there,
  they get the boxes, until they stay twice as long as before. Beside other viewports, a slice has
  half the line. With 2048 × 2048 × 60 samples at 200 Mbit/s and two steps a second, 50 of 59 slices
  were sharp in time in a simulation, and 23 without this rule.
- Somebody who has gone to a slice and stays for half a second gets the rest of it before the
  viewports beside it show anything, if it is no larger than such a portion. Until then these
  have the line, so that they get on also while somebody goes from slice to slice. A level in
  between comes later if it costs more than the slice itself: files often have coarse levels in
  thicker chunks.
- A block of a volume, or of a slice along another axis, may be cut from a hundred megabytes of
  chunks. Such a long block gives way. The details of the slice with the least to load wait
  neither for what it still needs of the line nor for its memory. The slices beside that one do
  wait: cut from small cubes, each of them needs as much, and would take the line from the one
  that can be sharp first. Blocks of that one are large then, too, so they count as long only
  beyond a portion.
- The [reader](../../crates/lens-data/src/reader.rs) has no more on its way for long blocks than
  arrives in a quarter of a second and until the next answer can begin, as its last answers have
  told. It counts what has arrived of each answer, too: fetches that begin together end together,
  and after each round the line would be idle. Chunks are often packed. As much of one has arrived
  as of its answer, and the server says how long that is.
- Nothing that is on its way is given up because something else is more urgent. Half an answer
  would have to be loaded again. The one exception is a level that is finer than the size of a
  volume allows.
- Until somebody has moved along an axis or in time, the neighbours there are a guess. They are
  read while nothing else is, and only if they are no larger than such a portion: one that is cut
  from a tile of every image would hold up whoever goes on along another axis. From then on those
  along this axis have a share of their own, and there are more of them the faster somebody goes:
  as many steps as they take in a quarter of a second, but between 6 and 32.
- A view can say that it plays. The host then goes through time or slices by itself, and waits for
  each step. The next ten are loaded ahead, after the last one the first, and no neighbours along
  other axes. Long blocks give way to them, too, or each would come too late. No slice counts as one
  that somebody stays at: the next one matters more than the rest of it. The step before stays until
  the next one has no holes, and for up to half a second until that has all its details. If this was
  not enough once, the steps come without them until one has them in time. Until then, a viewport
  loads the rest of a step only if it is little, or once the next step has all that it needs there.
  Details that cost more than a coarse picture wait at least until the next step has that one, or
  even a few of them would hold up every step. Another slice that somebody takes meanwhile does not
  wait for the details either. What is too large for the line altogether is shown coarser while it
  plays ([ADR 18](0018-what-plays-keeps-its-pace.md)).
- A volume that is mostly empty gets a [finer level](../../crates/lens-plan/src/planner/sparse.rs)
  than its size allows. That one is loaded only while nobody waits for anything else, and its
  requests end as soon as somebody does. So the next slice and the next time point come hardly
  later than without it. While time plays there is no such level: the next ten steps come first and
  need the memory, and each one is gone before more of it could arrive. A video waits for every
  picture. If there is a volume, its host goes through time like somebody who does it by hand.

## Consequences

- At 50 Mbit/s, a file with four channels that is opened again shows its picture after 0.15 s,
  and the next file after 0.25 s (1.2 s when what came from the browser's memory was counted).
- At 10 Mbit/s, the smallest level of a stack with 1024 × 1024 × 400 samples needs 42 s. Another
  slice that somebody clicks on meanwhile is there after 3 s in the middle, and after 7 s at most
  (22 s and 41 s when all of that level was requested together).
- What becomes urgent is seen soon, and is sharp soon. With 1024 × 1024 × 192 samples in four
  viewports at 50 Mbit/s, a slice that somebody clicks on while the volume is loading is sharp
  after 1.2 s at most (20 s when it waited for the blocks of the volume). On average, the volume
  is there as early as before. A slice along another axis is sharp only when all images are there, if
  the file has no other chunks for it.
- Small cubes bring many slices at once. With 512³ samples in cubes of 64, those of one slice take
  5.4 s at 50 Mbit/s. It is sharp after 7 s (12 to 16 s when its blocks gave way to the slices
  beside it).
- The first answers from a distant server are small, and say little about a fast line. At
  900 Mbit/s and 150 ms, a stack of a few images is there up to 0.25 s later because of that.
- A stack with 2048 × 2048 × 160 samples and without smaller levels, on a disk that reads 150 MB
  a second, shows its first slice at 50 Mbit/s after 1.6 s, sharp (9.1 s when it waited for the
  smallest level, and 10.8 s until it was sharp). A volume beside it has something to show after
  9.1 s, as before. On a phone it has at 900 Mbit/s after 11.1 s instead of 9.0 s, because three
  slices, which are there after 0.4 to 2.8 s, are read from the same disk. At 10 Mbit/s, and from a
  disk that reads 2.5 GB a second, the coarse picture comes after 1.2 s instead of 0.9 s, because it
  shares the line with the slice. That is sharp after 7 s instead of 16 s.
- `crates/lens-plan/tests/slow_lines.rs` plays whole sessions over simulated lines. A change to
  the loader has to keep them quick, and shows there what it does to the others.
- Dragging through a volume that has its slices 64 to a chunk does not stop where the next
  chunks begin, if the line can carry them at all. With 512³ samples in four channels from a
  server on the same computer, 114 slices of 120 are on screen each second. With always 6 steps
  ahead there were 89, and gaps of 67 ms.
- At 200 Mbit/s, a time series with 1024 × 1024 samples in two channels and 60 time points plays
  two and a half times in 20 s, and is always sharp. If it did not wait for details it would need
  only 15 s, at 10 steps a second, but change between coarse and sharp 22 times.
- At 100 Mbit/s, 40 time points of a stack with 512 × 512 × 100 samples play in 4.3 s in four
  viewports, where not all details come in time. It took 7.8 s when those of one step shared the
  line with the next steps.
- The first step along another axis than the last one may be coarse for longer. With 1024 × 1024 ×
  40 samples at 200 time points and 50 Mbit/s, the next time point is sharp after 0.8 s if somebody
  takes it a second after another slice. If both axes had the same share of the line it would be
  sharp at once, but whoever goes through time at two steps a second would see nothing sharp.
- A video through time of a mostly empty volume with 1024³ samples of 16 bits, in cubes of 128,
  takes 2.5 s for each picture at 200 Mbit/s. At the level that its size allows it would take 1.0 s.
  If its host said that time plays, and the finer level came all the same, it would take 2.6 s.
- Chunks that compress very differently make the estimate wrong for a moment. The line is then
  idle, or busy with more than it should be, for as long as one chunk takes.
- A host that says nothing is taken for one next door to its server. The command-line program
  and the tests are such hosts.

## Alternatives

*A fixed number of requests* fits one line and one size of chunk. *Everything at once, with
priorities* leaves the order to servers and proxies, many of which ignore them, and what was
sent for nothing has used the line. *`navigator.connection`* exists in Chromium only, and gives
rounded values about the last minutes instead of the server at hand.
