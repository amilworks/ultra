# 13. The server computes what a file lacks when it is asked for

Accepted, 2026-12-22. [Decision 20](0020-files-of-microscopes.md) adds the files of common microscopes,
and [decision 21](0021-pictures-in-hdf5.md) HDF5.

## Context

Decision 6 presents every file as OME-Zarr. Three things were still missing.

- A NIfTI volume has one level. A CT of 512 × 512 × 600 has 300 MB. All of it had to travel
  before a volume could be drawn, and a phone, which has room for 160 MiB, left half out.
- Most files from microscopes are TIFF, and most others are PNG or JPEG. A chunk of a TIFF
  is not always a range of the file: strips are thin, LZW and Deflate are packed in ways of
  their own, and every page has its own list of offsets.
- Files of microscope vendors need a library that only the image service has.

The usual answer is a derivative: convert the file once, store it, and wait for it. The
platform has that already, with a queue, locks, manifests and a cleaner. Most uploads are small
enough that the conversion costs more than all requests that are ever made.

## Decision

The control plane reads NIfTI, FreeSurfer, TIFF, PNG and JPEG itself, in pure Go, and computes when asked:

- **Level 0 has the numbers of the file.** Nothing is scaled or rounded. Only a palette becomes
  its colours, and a transparent PNG is laid over white.
- **Coarser levels are computed from level 0**, chunk by chunk, by the rule of
  `docs/picture.md`: the average of all samples that a sample covers. They are the same
  numbers that the engine's own writer would store, bit by bit, which a test checks.
- **Level 0 comes a second and a third time**, in chunks that are flat across x and across y. In
  most files a chunk is an image or a tile of one. A slice across x has a line of each, so without
  other chunks all of a stack would travel for it. The numbers are those of the file here, too. It
  is done for volumes from 32 MiB on. At 200 Mbit/s a smaller one is there as a whole after about a
  second, and then every slice of it is there at once, also without the server.
- **Labels are never averaged.** There is a second set of levels with the most frequent label.
  A file rarely says whether its numbers are labels, so the request says it:
  `?semantics=labels`. Then the levels that a file has itself are not used either, because nobody
  knows whether they are averages. Only if the file is too large for others to be computed are they
  used after all, and a note says so.
- **No level is written to the disk.** Decoded and computed parts stay in a cache in memory of
  fixed size. The addresses never change their content, so the browser keeps what it got. Only a
  packed volume, such as a `.nii.gz`, is unpacked into the derivative cache, as the previous viewer does
  it. These copies have a limit together, and can always be made again.
- **What takes too long is refused**, and the previous viewer opens it: volumes of more than
  4 GiB, or 1 GiB if they are in a packed TIFF, and stacks whose strips would have to be unpacked
  again and again. `docs/wire.md` has all the limits.
- **A converted copy is used where one exists** and the server does not read the file itself,
  refuses it, or would have to decode a photo of more than 192 MiB. The platform makes them of
  vendor formats, of every TIFF and of large images, unless
  [a setting](0022-without-converted-copies.md) says that only files which need one get one. The copy
  holds the original numbers. We compared all 2,097,152 samples of a Leica file and found no
  difference.

## Consequences

- An upload can be opened the moment it is there. There is no queue to wait for, and nothing to repair
  after an error. Only the copies of packed volumes have to be cleaned up.
- The server needs processor time for each first look at a file. A chunk of the smallest level
  costs as much as reading the volume once. At most as many requests as there are processors
  work at the same time; the others wait, except for parts that lie ready.
- The first slice of a stack does not wait for that. The document says from which level on they
  are computed, and the engine loads the slice from level 0 beside them, because it needs little of
  the file. If the server has more than one processor, it keeps one for that. Whatever shows the
  volume still waits for the smallest level.
- With HTTP/1.1 a browser has six connections to a server. Where a picture needs six chunks of the
  smallest level or more, as a large stack does beside its volume, they take all of them, and the
  slice waits until the first one is ready. With HTTP/2 it does not.
- The first slice across x or y of a stack with 1024 × 1024 × 300 samples of 16 bits needs 6 MB
  instead of 630 MB. The next eight are 5 MB more, so whoever goes on needs the server, as for
  slices across z.
- What is packed can only be unpacked in whole strips or tiles. In most TIFF files a strip is as
  wide as the image, so a slice across x needs all of them, and one across y needs one of each
  image. There is no room to keep those of many people. So the chunks are deep enough for a strip to
  be unpacked no more than four or five times until somebody has seen every slice that it is in. If
  six people go through all slices of a large stack as fast as they come, that takes up to five
  times as much of the processors as if each of them loads the whole stack. No more than half of the
  processors work at such chunks, so that everybody else goes on.
- For other slices all images travel. So they do for those of an OME-Zarr store whose chunks are
  images, because stores are sent as they are.
- It also needs memory: 384 MiB for parts that it keeps, 256 MiB to compute and to send,
  512 MiB for the decoders of PNG and JPEG, and up to 300 MiB for where the samples of TIFF files
  lie. Clients that read slowly hold only what is sent to them, and those that read nothing for no
  more than 30 seconds.
- The code that reads files is code that reads hostile input. It is written in Go, without C
  libraries, checks every size against the length of the file and a limit before it reserves
  memory, and is tested with broken files.
- Each format can be switched off on its own.

## Alternatives

*Derivatives for all files.* Fast afterwards, slow at first, and the platform would keep every
upload twice.

*Averages in the browser.* The data would have to travel first, which is what the levels are to
avoid.

*Byte ranges only.* `docs/wire.md` had it that way. It keeps the server simplest and is still
what happens for level 0 of a NIfTI file, but it cannot serve LZW, thin strips or a phone.
