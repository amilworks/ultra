# 6. Every file reaches the browser as OME-Zarr

Accepted, 2026-12-22

## Context

The backend answers seven kinds of image request today: slices, tiles, atlases, fused
planes, scalar volumes, histograms and thumbnails. Each exists in more than one language,
applies windows and colours in its own way, and disagrees with the others in a pixel or a
rounding rule somewhere.

## Decision

The browser gets one kind of data: chunks of an OME-Zarr store, as defined in
`docs/wire.md`. OME-Zarr stores are served as they are. Other formats are *presented* as
OME-Zarr:

1. NIfTI, the volumes of FreeSurfer, TIFF, OME-TIFF, PNG, JPEG, the files of common microscopes and
   HDF5 by the control plane, which reads them when it is asked. [Decision 13](0013-levels-on-demand.md)
   says how, [decision 20](0020-files-of-microscopes.md) which microscopes, and
   [decision 21](0021-pictures-in-hdf5.md) what of an HDF5 file.
2. Files of other microscopes and large images through the converted copy that the platform
   makes of them anyway.

For every other format, such as DICOM, the document route answers `415` and the interface opens the
previous viewer. Each format that is presented replaces a rendering path of that viewer.

## Consequences

- A change of window, colour or projection costs no request, and another slice or time point only
  one for what is not there yet.
- Responses never change, so browsers keep them for a week and do not ask again.
- The server reads files, checks access and sends numbers. It has no windows, colours or
  projections. The small pictures in the list of files are the exception; they are drawn in the
  simplest contrast. The old routes can go when their last caller has moved.
- Samples that the server presents are packed with gzip on the way. That makes scans about half as
  large, and masks far smaller than that.

## Alternatives

*Rendered tiles* are small but fix the window on the server. *A format of our own* would
need a second reader for the OME-Zarr stores that users already upload.
