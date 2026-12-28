"""Limits that several modules of the image services share."""

from __future__ import annotations

# The Go server refuses the same: backend/shared/imaging_limits.json.
MAX_COMPOSITE_CHANNELS = 8
MAX_TILE_EDGE = 1024
# Long edge in pixels of a picture that is shown only while somebody moves through a stack: still
# sharp in a usual window, and far less to decode and send than a whole plane.
SCRUB_MAX_DIMENSION = 1024

# So many channels are scored for the ones that an image opens with.
MAX_VIEWERINFO_SIGNAL_CHANNELS = 8
# Long edge of a plane in an atlas. A stack of 100 planes then fits a canvas and the memory of a
# graphics card, and it is still sharp.
ATLAS_CELL_CAP = 256
