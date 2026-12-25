# 5. Two brick shapes: planes and cubes

Accepted, 2026-12-22

## Context

Most microscopy files and all NIfTI files are stored plane by plane. A viewer opens on a
slice and people scrub through slices. With cubes only, showing one slice would load 64.

## Decision

A slice across z uses **planar** bricks, 256 × 256 × 1. So does a slice across x or y of a
file that is large or has thin chunks. In a small file with deep chunks it uses the cubes of
the volume, which are needed for the other views anyway. Volumes always use cubes; a thin
stack has flatter ones. Requests follow the chunks of the file: what one chunk holds for the
views on screen is asked for together, so that it is fetched and decoded once.

## Consequences

- The first slice costs one slice: about 0.5 MB for a 512² 16-bit CT, instead of 32 MB.
- Neighbouring slices can be loaded ahead in both directions, which makes scrubbing smooth.
- A file with deep chunks costs a whole layer of chunks for one slice. The reader therefore
  keeps chunks as they are stored, so that the next slice in the layer needs no request.
- A file shown as slice and as volume has a few planes in memory twice.
