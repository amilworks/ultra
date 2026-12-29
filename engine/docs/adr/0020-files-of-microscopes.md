# 20. The server reads the files of common microscopes itself

Proposed, 2026-12-25

## Context

CZI, ND2 and LIF files, and the older LSM, were shown through the copy that the platform converts
them to ([decision 13](0013-levels-on-demand.md)). That copy comes after a queue, a library that
reads the largest picture as a whole and needs up to 1.9 GB of memory for it, and a second program
that writes the tiles. It takes disk space beside the original, and holds only the largest picture.
Of a recording with 14 positions one was to be seen.

We looked at 249 files that people have: 213 LSM, 33 ND2, 2 CZI and 1 LIF. In none of them the
samples are packed. They lie in the file as plain numbers.

## Decision

The control plane reads the four formats itself, in pure Go:

- **`internal/microscope` reads CZI, ND2 and LIF.** It finds out which pictures a file has, and
  where the pieces of each plane lie. It describes a picture as `internal/tiff` does, so everything
  behind that is the same: levels that are computed when asked for, the cache, and the limits.
- **`internal/tiff` reads LSM**, which is a TIFF with a header of its own.
- **Whatever lies apart is a picture of its own**, such as the positions of the stage. Tiles are put
  together only in a CZI file, because the others do not say well enough how they lie.
- **What we do not know is refused, and not guessed.** The converted copy is shown for it, as
  before. `docs/wire.md` has the list. It concerns scans of slides more than anything else, because
  CZI files with those are usually packed as JPEG XR.
- **Each format can be switched off on its own.** Then its files are shown through their copies
  again.

## Consequences

- A file can be looked at as soon as it is uploaded. Eight files of 15 to 571 MB were complete on
  the screen after 0.25 to 0.41 s. With the conversion it was 0.9 to 3.1 s, without a queue. Once a
  copy exists, both ways are equally fast.
- All pictures of a file can be chosen.
- There is a small picture of a file in the lists as soon as it is uploaded, too.
- The platform still converts these files, because the previous viewer needs the copies.
  [Decision 22](0022-without-converted-copies.md) has the setting that saves this disk space and
  processor time.
- We maintain about 3,000 lines that read hostile input. The rules are those for the other formats:
  no C libraries, every size is checked against the length of the file and a limit, and there are
  tests with broken files.
- The judge of our readers is what others have written. `pylibCZIrw`, `nd2`, `readlif` and
  `tifffile` find the same samples as we do in all 46,529 planes of those files, and the same sizes,
  distances and names.

## Alternatives

*A reader in Rust* would be a second language on the server. Since the samples are not packed, there
is little that it could do faster. *The libraries of the makers*, where there are any, are not
written in Go. They would bring a C compiler into the build, and a broken file could stop the whole
server. *Decoders for JPEG XR and JPEG 2000* would be a large part of the code, for files of which
none was among those we looked at.
