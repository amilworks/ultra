# 12. One loop per ray, and one program per task

Accepted, 2026-12-22

## Context

Almost all of the time for a volume is spent in the loop along the ray. The first version was
written as one reads it: bricks, in them cells, in them planes, in them channels. It took 2 to
3 times as long as the present one. The definition of the picture asks for much: up to 8
channels, missing samples, light, coarser bricks in place of missing ones, and up to 64 rays
in a pixel.

## Decision

- **One loop** with a single way back to its start. A turn moves on to the next box if the last
  one was left, and then looks at one plane. A box is a brick, or a cell of 8³ samples, in
  which nothing can be seen or everything has to be looked at.
- **Rays walk in step.** A GPU follows many rays together and does for all of them what one of
  them needs. A layer of samples is looked at in even turns only, the middle between two layers
  in odd ones. No ray waits for more than one turn.
- **One program per task.** Mode, sample type, missing samples, filter, brick size and the
  number of channels (1, 2, 4, 8) are constants. The compiler removes what is not needed. Loops
  over channels are written out by `programs/source.rs`, because browsers do not unroll them.
- **Light is the expensive part**, so it is worked out once per layer of samples. The middle
  between two layers has the light of the first. That is part of the definition.
- **Every ray is a pixel of its own.** Several rays per pixel are drawn into a tile, one texel
  each, and gathered afterwards: for *Maximum* and *Mean* their values, before tone and colour,
  otherwise their colours. A slab in which a pixel would read more than 512 samples is divided
  in the same way, into up to 16 × 16 parts with some of its slices each.

## Measured

Apple M4 Max, 512³ 16-bit samples, 1920 × 1080. One unit is the time of the plainest renderer:
one dense texture, the GPU's filter, one plane per sample, nothing skipped (5.4 ms).

| Exact picture | Vessels (sparse), before | now | Head (dense), before | now |
|---|---|---|---|---|
| Maximum | 3.9 | 3.1 | 6.1 | 5.6 |
| Mean | 5.9 | 5.2 | 5.5 | 4.6 |
| Composite, lit | 9.1 | 6 | 43 | 25 |
| Surface, lit | 1.7 | 2.6 | 2.0 | 2.8 |

Previews take 0.6 to 3.5 units. Compiling a program takes 100 to 750 ms instead of 600 to 950.

What else we learned, and what a change should respect:

- A loop over channels inside the loop along the ray, or an array read at a variable place,
  costs more than all the rest.
- State that can change in the loop makes every turn slower, even if it is rarely used.
- Module-scope variables cost nothing compared with local ones.
- A colour table costs 10 to 30 %. `exp`, gamma and exact lengths cost little.
- An exact value on a layer takes four loads, which is as much time as four filtered samples.
  Only fewer loads would make it faster.

## Consequences

- Neither several rays in one pixel nor a thick slab can make a draw call too long. macOS ends
  a draw that does, and every later one of the process fails without an error. A single ray
  through 2048 samples of four lit channels still can. The engine notices that at rest, by a
  pixel that it reads back.
- There are many programs, and each has to be compiled before its first use. The engine compiles
  likely ones ahead ([0003](0003-exact-at-rest.md)), and with WebGPU it does so in the background
  ([0014](0014-programs-in-the-background.md)).
- The shaders are harder to read than the definition. `lens-cpu` is the readable version, and
  random scenes compare the two.

## Alternatives

*Compute shaders* do not exist in WebGL2. *Drawing the faces of bricks* with the rasteriser
needs blending in order and one pass per brick. *A distance field* skips faster than cells but
has to be computed again whenever the window changes.
