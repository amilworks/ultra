# 21. The server reads the pictures in HDF5 files itself, and only those

Proposed, 2026-12-25

## Context

An HDF5 file is a box for arrays with names. The previous viewer has a part of its own for them: the
image service reads the file with Python, draws each slice, and makes tables and charts of the rest.
The platform makes no copy of such a file. So Lens could open none of them, and they had none of
what it does with every other file.

We looked at 857 files that people have. 777 are from DREAM.3D, a program for the structure of
materials. 788 files have pictures, 1,373 in all. Most are volumes with 27 samples along each edge,
and the largest has 405 × 352 × 400. In all but one of these files the samples are not packed. The
other 69 have tables and curves. Two have maps of a diffraction camera, which are stored as lists.
None is from Imaris, BigDataViewer or ilastik. But these are what most large recordings and most
segmentations in HDF5 are written with.

## Decision

The control plane reads the pictures itself, in pure Go. Everything else stays in Python:

- **`internal/hdf5` is a small reader of our own.** It finds the arrays and their attributes, and
  reads a box out of an array. It writes nothing.
- **`internal/hdf5/pictures` says which arrays are pictures.** Mostly the file does not. The rules
  are close to those of the previous viewer, so both begin with the same picture. `docs/wire.md` has
  them. If a file names its axes, that goes before all rules.
- **Imaris and BigDataViewer cut a recording into thousands of arrays, and we put them together.**
  Each is looked for when somebody wants to see a part of it. The levels are those in the file, so
  even a recording that is too large to compute any can be looked at.
- **`internal/hdf5/filters` undoes the packings** that the library has itself, but for one that
  hardly anybody uses (`nbit`), and those of its usual plug-ins: Blosc, LZ4, bitshuffle and
  Zstandard.
- **Lens has a view for the rest, "Data".** The workspace fills it with the parts of the previous
  viewer: the list of the datasets, their tables, and the charts of the grains. Nobody has to leave
  Lens for them.
- **A file without a picture opens in the previous viewer at once.** Its name does not tell whether
  there is one, so `/viewer` looks into the file before it answers.
- **What we do not know is refused, and not guessed**, such as an array packed with Blosc2.
- **Only the array that somebody opens is looked into.** For the list of the pictures the reader
  needs what the file says about each array, and not where its pieces are.
- **There is one limit for all that is read, kept or compared to find out what is in a file**:
  128 MiB. A small file can be made so that it asks for much more: a million texts of length zero,
  or thousands of names that lead to the same place.
- **HDF5 can be switched off on its own.** Then the previous viewer opens these files again. So can
  Imaris, whose files are then shown through their converted copies.

## Consequences

- These files have all that others have: every slice and every sample, the contrast, the values
  under the pointer, lengths, and several channels. Of the largest one the previous viewer shows
  every second slice, and an eighth of the samples as a volume.
- It is not much faster. The first slice is there after 0.14 s instead of 0.20 s, on one computer
  and without a network between. The largest volume is complete after 0.26 s, and that eighth of it
  took 0.55 s. All its 57 million labels are 10 MB on the way.
- It takes 0.3 ms to find out what is in a file, and 9 ms for the slowest of the 857. A file with
  600 packed arrays takes 1.3 ms. It took 2.1 s to look into all of them.
- The list can have an array that turns out to be damaged. Lens says so when somebody opens it, and
  the picture before stays.
- Python still reads each file, for "Data".
- Two places know which picture is first. A test of the image service opens the test files of the
  control plane, and fails if they no longer agree.
- We maintain about 5,800 more lines that read hostile input, by the rules of
  [decision 20](0020-files-of-microscopes.md).
- The judge of our reader is `h5py`, which uses the library by the makers of HDF5, and for packings
  that it cannot undo their own libraries. We find the same numbers in 41,743 arrays, 2 GB in all.
  One more is packed with Blosc2, and we refuse it.
- We had no real file of Imaris, BigDataViewer or ilastik. The names in our test files are those
  that the programs themselves write, and the reader of Bio-Formats asks for the same ones in a file
  of Imaris. Somebody should still open a few real ones before they rely on it.

## Alternatives

*A ready-made library in Go* gives every number as a floating-point number of 64 bits. That is not
what the file has, and takes up to eight times as much memory. *The library by the makers of HDF5*
is written in C. It would bring a C compiler into the build, and a broken file could stop the whole
server. *Python for the pictures as well* would need everything a second time that the control plane
has for the other formats: levels, cache, limits and checks of access. *All of it in Go* would mean
to write the tables and charts anew, which work, and which nobody waits for.
