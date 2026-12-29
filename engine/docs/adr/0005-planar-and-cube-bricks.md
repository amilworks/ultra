# 5. Two brick shapes: planes and cubes

Accepted, 2026-12-22

## Context

Most microscopy files and all NIfTI files are stored plane by plane. A viewer opens on a
slice and people scrub through slices. With cubes only, showing one slice would load 64.

## Decision

A slice across z uses **planar** bricks, 256 × 256 × 1. So does a slice across x or y of a
file that has chunks for such slices or only thin ones, or is so large that three slices beside a
volume have no room for cubes. Otherwise it uses the cubes of the volume, which are needed for the
other views anyway, and it does so too if the volume has brought all of the level that it needs.
Volumes always use cubes; a thin stack has flatter ones. Requests follow the chunks of the file:
what one chunk holds for the views on screen is asked for together, so that it is fetched and
decoded once.

## Consequences

- The first slice costs one slice: about 0.5 MB for a 512² 16-bit CT, instead of 32 MB.
- Neighbouring slices can be loaded ahead in both directions, which makes scrubbing smooth.
- A file with deep chunks costs a whole layer of chunks for one slice. The reader therefore
  keeps chunks as they are stored, so that the next slice in the layer needs no request.
- A file shown as slice and as volume has a few planes in memory twice.
- Exact slices across x and y need a tile of every image if a file has no thin chunks for them.
  Until three slices of 1024 × 1024 × 600 samples and a volume beside them are complete, 1.1 GB are
  loaded. With such chunks, which the server makes of most files (decision 13), it is a sixth of
  that.
