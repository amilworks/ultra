# 3. Exact at rest, fast in motion

Accepted, 2026-12-22

## Context

The GPU's own filter blends neighbouring samples with weights of 8 bits. On 16-bit data that
is wrong by up to 128 counts. Reading the samples and blending them in the shader is right,
but one exact value takes four to five times as long as a filtered one. A volume also needs
several rays per pixel when a pixel is wider than a sample. An old laptop cannot do all that
60 times a second.

## Decision

- `docs/picture.md` defines the exact picture. The shader computes it with its own blending.
- While a viewport changes, it is drawn as well as fits into one frame. The engine takes the
  first of these that does: the exact picture; the GPU's filter with one ray per pixel, planes
  one sample apart and every second slice of a slab, but no more than 64; the same with fewer
  and fewer pixels, planes and slices.
- The engine measures how long the GPU takes for all that it draws for one refresh, and knows
  no list of devices. A picture counts by the samples it reads. A GPU that has drawn nothing
  yet is taken for a weak one.
- The GPU does not tell this time. It reports when it is done, once before the strokes and once
  after them, and the time between the two counts. Safari lets the worker wait after a tick until
  the GPU has drawn the canvas, so both reports are heard at once. The worker sends itself a
  message after every tick. If that is late, it counts how long the GPU has had the strokes.
- That time says whether a refresh was too much, but not how much more would fit: a GPU with
  little to do lowers its clock, and then takes 6 to 15 ms for anything. So there are two
  limits. A refresh *should* take 9 ms, or 5 ms if the screen shows more than 80 pictures per
  second. After four pictures, quality rises to the best that fits into that. A refresh *may*
  take 13.5 ms, or half the time between two changes if that is more, up to 25 ms. Quality
  falls when the last two both took longer.
- Between the two limits, quality rises by trying: after four pictures in a row that were not
  too long comes the next step, which is at most twice the work. If that is too much again, the
  next try waits for twice as many pictures, up to 128.
- On a quick screen the second limit comes too late, and pictures would appear at uneven times.
  So quality also falls, down to 0.43 of the resolution, when the GPU was not ready for two of
  the last 16 frames.
- A viewport that has not changed for 120 ms is drawn exactly, in pieces that each fit into
  one frame, and swapped in when complete. Pieces grow until they take as long as they should,
  and shrink only if they take too long. Otherwise they would get ever smaller on a GPU that
  has lowered its clock.
- While somebody waits for that picture, to save it or for a video, it begins without this rest:
  nothing will change before it is there. A video of 240 pictures in which a volume of 256³ samples
  in two channels turns once takes 6 s instead of 8 to 9 s. Pictures that are exact at once, like
  most slices, come no sooner.
- A piece consists of many stretches of 8 rows, and any few of them that follow each other are
  spread over the whole picture. A GPU hands out blocks of 32 × 32 pixels to its many parts, and
  a piece of a few whole blocks keeps only a few of them busy (see below). Such a piece is also
  a fair sample: rays through empty space take no time, and wherever they are, every piece has
  its share of them. So it tells how long the next one will take.
- Without a graphics card a stretch has 32 rows, because the processors divide a block among
  them by its rows. With several rays per pixel it has 32 too: they have rows of their own.
- A round may take long however little it carries. The longest ray can need more than a frame
  all alone, and a GPU that has lowered its clock takes as long for anything. That time follows
  from the straight line through the sizes and times of the last rounds. At least as much again
  is then spent on what a round carries, but no more than 50 ms. Every fifth round is half as
  large again as those before it, or their sizes would never differ.
- A round that takes much longer than expected counts as three times longer at most, or as 40 ms
  if that is more. Another program may have needed the GPU.
- If the exact picture takes longer than 0.4 s, and longer than eight rough ones, a better
  preview comes first. It takes at most a quarter of the time of the exact picture, which
  comes that much later.
- A picture is called exact once a pixel that was drawn after it has been read back. A system
  that takes the GPU away does not always say so.
- Programs that are likely to be needed are compiled while the first data loads. Compiling
  takes 0.1 to 0.8 s on a GPU, up to 8 s where the processor draws, and would otherwise fall
  into the first gesture. With WebGPU that happens in the background
  ([0014](0014-programs-in-the-background.md)).

The exact picture of 512³ samples in 4 channels, 1920 × 1080 pixels, on an Apple M4 Max, and one
of 256³ samples, 960 × 540 pixels, drawn by the processors of the same computer. Times in
milliseconds:

| Rows of a piece | GPU: all pieces | longest | Processors: all pieces | longest |
|---|---|---|---|---|
| all at once | 104 | 104 | 451 | 451 |
| 16 rows, one below the other | 378 | 12 | | |
| 32 rows, one below the other | 345 | 16 | 424 | 50 |
| 64 rows: 8 in each of 8 blocks | 131 | 12 | 911 | 180 |

## Consequences

- Every device ends with the same picture. Slower ones take longer to get there. On a fast
  one, slices and many volumes are exact even while they move.
- The change from preview to exact is visible as a slight sharpening. The report says which
  of the two is shown. A capture waits for the exact one, for 5 seconds at most, and says so
  if it did not get it. A video asks again until it has it.
- A page in the background has no refreshes, so nothing is drawn there. A picture that somebody
  waits for is: if no refresh has come for 200 ms, the worker goes on without them. Not on phones,
  which take the GPU away from such a page.
- Two ways to read a sample, both tested.

## Alternatives

*Always exact* is unusable on weak hardware. *A quality setting* asks the user to do the
engine's work. *Progressive refinement by noise* never says when it is done.
