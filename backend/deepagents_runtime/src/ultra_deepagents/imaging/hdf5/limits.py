"""How much of a file one answer may read and show.

The viewer names these limits where they shorten what a person sees.
"""

from __future__ import annotations

MAX_TREE_NODES = 4000  # total nodes visited during the viewer tree walk
MAX_TREE_DEPTH = 64  # guards against pathological deep nesting / cycles
MAX_GROUP_CHILDREN = 512  # children materialized per group (rest → truncated)
PREVIEW_MAX_PLANE = 2048  # long-edge cap (px) for a preview slice plane
PREVIEW_MAX_VOXELS = 32_000_000  # preview grid voxel cap (~128MB float32); bounds volume+atlas
READ_MAX_BYTES = 256 * 1024 * 1024  # what one read may bring into memory (a float64 preview volume)
READ_MAX_CHUNKS = 65_536  # chunks one read may touch; HDF5 keeps about 8 KB for each
SAMPLE_MAX_VALUES = 2_000_000  # values sampled for statistics + histogram
WINDOW_SAMPLE_VALUES = 400_000  # values sampled for the robust display window
TABLE_MAX_ROWS = 500  # rows in one table preview window
TABLE_CHART_MAX_ROWS = 4000  # rows sampled for table preview charts
HISTOGRAM_MAX_BINS = 256
DISCRETE_MAX_LABELS = 64  # >this many distinct integers → treat as continuous
LABEL_MAX_UNIQUE = 256  # unnamed integer volume with ≤this many distinct values → label_volume
ATLAS_CELL_CAP = 256  # matches viewerinfo.ATLAS_CELL_CAP (kept local to avoid import cost)
SAMPLE_CORNER = 4  # per-axis size of the sample_values corner block
SAMPLE_CORNER_AXES = 4  # axes it extends along: the last ones
MAX_ATTRS = 48  # attributes materialized per node
MAX_ATTR_ARRAY = 32  # elements kept from an array-valued attribute
MATERIAL_PHASE_MAX_NAMES = 256  # stored ensemble labels read by the materials probe
MATERIAL_PHASE_MAX_ITEM_BYTES = 1024
MATERIAL_PHASE_MAX_TOTAL_BYTES = 16 * 1024
MATERIAL_ORIENTATION_MAX_ROWS = 2000
FEATURE_ID_SCAN_CHUNK_VALUES = 1_000_000
FEATURE_ID_MAX_TRACKED_IDENTITIES = 1_000_000
MAX_METADATA_ITEM_BYTES = 4096
MAX_METADATA_TOTAL_BYTES = 64 * 1024
FEATURE_FILTER_MAX_IDS = 64
FEATURE_FILTER_MAX_QUERY_BYTES = 1024
FEATURE_ID_UINT32_MAX = (1 << 32) - 1
