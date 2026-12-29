# 22. The platform makes converted copies only for those who need them

Proposed, 2026-12-26

## Context

After each upload the platform converts every file of a microscope, every TIFF, and every other
image from 16 MiB on. The copy is a TIFF with tiles and coarser levels. The conversion waits in a
queue, takes up to 1.9 GB of memory, and needs up to as much space on the disk as the file has: for
eight files with 1.73 GB in all it was 1.09 GB.

Two parts of the platform show these copies: the previous viewer, and Lens for files that it
refuses. We looked at 669 files that people have and that are converted. Lens opens 665 of them
without the copy ([decision 13](0013-levels-on-demand.md),
[decision 20](0020-files-of-microscopes.md)). The other four are damaged. The server draws the small
pictures in lists itself where there is no copy. So for these files only the previous viewer still
needs it.

## Decision

- **`ULTRA_CONTROL_LENS_ENGINE_REPLACES_COPIES=true` makes the platform convert no file that Lens
  opens itself.** Files that it refuses, and photos that are faster to look at through their copy,
  are converted as before. The setting is off by default.
- **Whoever opens a file in the previous viewer gets the copy then.** They see that it is being
  prepared, and the picture when it is there. `/viewer` makes a copy for everybody who asks without
  saying that Lens will do, so pages from before this change work as well.
- **No copy is removed.** Those that exist are used as before.
- **Lists lose nothing without the copies.** They let people move through the slices or the time
  points of a file that the server draws itself, too, and there are small pictures of HDF5 files as
  well. All frames of a file are equally bright, so that nothing flickers. Of the samples of a slice
  one in 2,000 may lie beyond what is black and what is brightest.

## Consequences

- It took 11 to 75 ms to draw the small picture of a TIFF or a microscope's file, and 2 ms for HDF5:
  the median for each kind that we have many of, among 1,495 files. The slowest took 0.28 s. The
  next frame took 0.2 to 58 ms.
- Before, a single broken pixel could make a small picture dark. Among 213 files of a confocal
  microscope there were 40 that are now more than twice as bright, and in about 20 of 33 files of
  another one a channel could hardly be seen.
- With the setting, an upload costs the platform the space for the file and nothing else.
- With the setting, going back to the previous viewer is slow: a file of 571 MB takes seconds, and
  longer if others wait for theirs. So Lens should have proved itself before somebody switches it
  on.
- A list looks into no file. Of a few HDF5 files it turns out only when somebody asks for the small
  picture that there is none.

## Alternatives

*To make every copy later*, when the server has nothing else to do, would keep the way back short,
but it would save no space. *To remove the copies that exist* would save space at once. That can be
done later, when nobody needs the previous viewer any more, and it cannot be undone. *Small pictures
with exactly the contrast and the colours of Lens* need its tables and rules a second time, in Go.
We had written that. It was 560 lines more, which somebody has to keep in step, and a list is there
to find a file again.
