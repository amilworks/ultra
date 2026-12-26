# 10. Patients are shown upright

Accepted, 2026-12-22. To be confirmed by a clinical user.

## Context

A NIfTI volume is usually stored so that rows run from back to front and slices from feet
to head. Drawn as stored, an axial slice has the nose at the bottom and a coronal slice
has the head at the bottom. Today's viewer does that, with correct letters at the edges.

## Decision

When a file says how it lies in the patient, slices are mirrored and turned by quarters so
that the front and the head are at the top. The patient's left is on the left of the screen
(neurological convention), and a sagittal slice looks to the right. In the
radiological convention left and right change places, and a sagittal slice looks to the left.
"Radiological" is a choice in the interface; the engine also knows "as stored". The letters at
the edges move with the picture. When a file does not say, nothing is turned and there are no
letters.

## Consequences

- Pictures agree with other neuroimaging tools at first sight.
- They differ from the previous viewer, which draws a file as it is stored: one stored as RAS
  stands upside down there, LAS is turned by 180°, and LPS, the order of DICOM, is mirrored.
- The control plane lays the small picture of a NIfTI or FreeSurfer file out in the same way if this
  engine opens it (`lens_screen.go`), with the side on the left that the reader has chosen in the
  interface.
- Volumes are never mirrored, whatever the convention.
