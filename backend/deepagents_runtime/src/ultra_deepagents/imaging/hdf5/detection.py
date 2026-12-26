"""Which file names open in the HDF5 viewer."""

from __future__ import annotations

import re

# ONLY these extensions are treated as HDF5-*data* (the tree/dataset explorer, and
# the DREAM.3D materials dashboard when that schema is detected). Every entry is a
# container that is ALWAYS HDF5 and is NEVER a single renderable image, so the
# explorer is the right home for it.
#
# Detection is an extension ALLOWLIST, never HDF5 magic-byte sniffing — precisely so
# HDF5-*based* formats that belong elsewhere keep their routing:
#   * ``.ims`` (Imaris)  -> an IMAGE; libbioimage/bioio decode it.
#   * ``.mat``           -> only v7.3 is HDF5 (older ones are not); not a tree target.
#   * ``.nc`` / ``.nc4`` -> NetCDF: v3 is not HDF5, and NetCDF4 has its own dimensional
#                           conventions a generic tree walk would misrepresent.
# Keep this list in sync with Go ``isHdf5Upload`` (handlers.go) and the frontend
# ``isHdf5ResourceName`` (ResourceBrowser.tsx) — a mismatch means the grid requests a
# thumbnail the sidecar won't render, or skips one it would.
HDF5_DATA_EXTS = (
    # Generic HDF5 containers.
    ".h5",
    ".hdf5",
    ".hdf",
    ".he5",
    # Materials: DREAM.3D reconstruction pipelines + EBSD orientation scans.
    ".dream3d",
    ".h5ebsd",
    # Single-cell bio: AnnData / Loom matrices.
    ".h5ad",
    ".loom",
    # NeXus: neutron / X-ray / synchrotron beamline data.
    ".nxs",
)


def is_hdf5_data_file(name: str) -> bool:
    """True when ``name`` has an HDF5-data extension (tolerating a numeric
    series/page suffix like ``vol.h5_2``). ``.ims`` and other HDF5-based image
    formats are excluded. The suffix tolerance is anchored to the END of the
    name — a bare substring match would hijack rasters like ``scan.h5_v2.tif``
    into the h5py path and break their previews."""
    lower = (name or "").strip().lower()
    for ext in HDF5_DATA_EXTS:
        if lower.endswith(ext):
            return True
        if re.search(re.escape(ext) + r"_\d+$", lower):
            return True
    return False
