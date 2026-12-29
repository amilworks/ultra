# 4. A pool of bricks and a page table written from scratch

Accepted, 2026-12-22

## Context

Files are larger than GPU memory, often by a factor of 100. Only what is visible, at the
resolution of the screen, needs to be there.

## Decision

- Samples live in **bricks**, 64 on each edge, in one large 3D texture. The texture is divided
  into pages of 256 × 256 × 64 samples. A page holds bricks of one shape, so cubes and slices
  share the memory and whichever is in use gets it.
- A **page table** says for each visible brick of each level where it is. The planner writes
  it from scratch from the list of loaded bricks, for each viewport.
- A shader walks from the wanted level to coarser ones until it finds a brick.
- A brick whose samples are all equal takes no memory. Entries carry an upper bound of the
  brick's brightness, so rays pass empty bricks in one step.
- A second, small texture holds the smallest and largest code of every **cell** of 8³ samples.
  Rays pass empty cells in one step too. The reader measures cells when it cuts the brick.
- Bricks have **no border** of repeated samples. A position between two bricks looks both up.
- One resolution level per viewport. If the best one does not fit, the finest one that does is
  used and reported. Of a volume, bricks that take no memory do not count. The coarser level and a
  sample tell how many those are, if there are at most 8,192 bricks and eight times as many as fit.

## Measured

A dense and a sparse volume of 512³ 16-bit samples, 1920 × 1080, Apple M4 Max; natively, and
with WebGPU and WebGL2 in Chromium.

- *Cells* make volumes with empty space 2 to 5 times as fast. In dense tissue that hides
  what is behind it they cost 10 to 25 % with the GPU's filter and save 35 % with the exact
  one.
- *Borders.* Without a border the picture is the same, bit for bit. A frame takes 16 to 26 %
  longer with the GPU's filter (0.5 to 0.9 ms) and 0 to 10 % longer with the exact one. With
  one, bricks take 5 to 10 % more memory, and need either their neighbours before they can be
  shown (a quarter more chunks for a volume, twice as many for an oblique slice), or a second
  upload when those arrive. We take the simpler flow of data.
- *Edges of 32* are 3 to 20 % slower than 64 once there are cells, and need eight times the
  entries.

## Consequences

- There is no incremental state to go wrong. A test compares every entry with the slot's real
  content after every step of random histories.
- Bricks are independent: each can be shown as soon as it arrives.
- The table is rewritten for each change: about 0.1 ms per 10,000 entries.
- Browsers empty a texture before its first use. If it may be drawn to, the GPU does that;
  otherwise Chromium copies zeros from a buffer as large as the texture, which fails above
  256 MB and leaves a black picture. So the textures may be drawn to, though nobody does.

## Alternatives

*An octree* adapts the level along the ray, which matters for data far larger than ours, and
is hard to filter exactly. *One texture per level* is simplest and fails at the first large
file. *Tiles as separate textures*, as in map viewers, does not extend to volumes.
