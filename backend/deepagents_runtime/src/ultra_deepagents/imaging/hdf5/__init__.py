"""The HDF5 viewer: trees, datasets, pictures, tables and DREAM.3D files, read with h5py.

It answers in the shapes that the viewer expects (``frontend/src/types.ts``, ``Hdf5*``).
Every answer is bounded: a tree has a largest number of nodes, a volume is thinned to a
preview grid, statistics come from a sample, a table is one window of rows. The viewer says
where something was left out, so a file of any size opens as a smaller, honest preview.

Lowest layer first: ``limits``, ``detection`` (file names), ``attrs`` (types and attributes),
``links`` (open a file, find objects), ``reading`` (the only way to read values), ``volume``
(what a dataset shows, its preview grid), ``dream3d_geometry`` (the grid of a DREAM.3D file),
``dream3d_features`` (its grains) and ``dream3d``, ``explorer`` (tree and summary), ``render``
(pictures and volumes) and ``tables``.
"""

from __future__ import annotations

from ultra_deepagents.imaging.hdf5.detection import HDF5_DATA_EXTS, is_hdf5_data_file
from ultra_deepagents.imaging.hdf5.dream3d import materials_dashboard
from ultra_deepagents.imaging.hdf5.explorer import (
    build_hdf5_viewer_info,
    dataset_summary,
    default_dataset_path,
)
from ultra_deepagents.imaging.hdf5.render import atlas_png, scalar_volume, slice_png, thumbnail_png
from ultra_deepagents.imaging.hdf5.tables import dataset_histogram, table_preview

__all__ = [
    "HDF5_DATA_EXTS",
    "atlas_png",
    "build_hdf5_viewer_info",
    "dataset_histogram",
    "dataset_summary",
    "default_dataset_path",
    "is_hdf5_data_file",
    "materials_dashboard",
    "scalar_volume",
    "slice_png",
    "table_preview",
    "thumbnail_png",
]
