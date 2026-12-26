"""Slices, thumbnails, atlases and scalar volumes of a dataset."""

from __future__ import annotations

import io
import operator
from typing import Any

from ultra_deepagents.imaging.errors import ImageRequestError, SourceDecodeError
from ultra_deepagents.imaging.hdf5.attrs import _is_integer_dtype, _is_numeric_dtype
from ultra_deepagents.imaging.hdf5.dream3d import (
    _feature_filter_ids,
    _resolve_feature_registration,
    _semantic_role,
)
from ultra_deepagents.imaging.hdf5.explorer import default_dataset_path
from ultra_deepagents.imaging.hdf5.limits import FEATURE_ID_UINT32_MAX, SAMPLE_MAX_VALUES
from ultra_deepagents.imaging.hdf5.links import (
    _object_address,
    _open,
    _resolve_dataset,
    _safe_close,
)
from ultra_deepagents.imaging.hdf5.reading import _shape
from ultra_deepagents.imaging.hdf5.volume import (
    _atlas_component_index,
    _atlas_scheme,
    _classify_shallow,
    _global_window,
    _interpret_volume,
    _read_preview_plane,
    _read_preview_volume,
    _refine_preview_kind,
    _sample_statistics,
    _strided_sample,
)


def _window_to_uint8(plane, lo: float, hi: float):
    import numpy as np

    scale = 255.0 / max(float(hi) - float(lo), 1e-6)
    a = np.asarray(plane, dtype="float32")
    return np.clip((a - float(lo)) * scale, 0.0, 255.0).astype("uint8")


def _label_to_rgb(plane):
    """Deterministic categorical palette: label→distinct color, background(0)→black."""
    import numpy as np

    p = np.asarray(plane).astype("int64")
    r = ((p * 131 + 53) % 256).astype("uint8")
    g = ((p * 197 + 97) % 256).astype("uint8")
    b = ((p * 251 + 149) % 256).astype("uint8")
    out = np.stack([r, g, b], axis=-1)
    out[p == 0] = 0
    return out


def _rgb_to_uint8(plane):
    """A (H, W, C) plane → (H, W, 3) uint8. uint8 data passes through; other dtypes
    are per-channel min/max scaled."""
    import numpy as np

    a = np.asarray(plane)
    if a.ndim == 2:
        a = a[..., np.newaxis]
    a = a[..., :3]
    if a.shape[-1] < 3:  # pad a 1/2-channel to 3 by repetition
        a = np.repeat(a[..., :1], 3, axis=-1)
    if a.dtype == np.uint8:
        return np.ascontiguousarray(a)
    out = np.empty(a.shape, dtype="uint8")
    for c in range(a.shape[-1]):
        ch = a[..., c].astype("float32")
        lo, hi = float(ch.min()), float(ch.max())
        scale = 255.0 / max(hi - lo, 1e-6)
        out[..., c] = np.clip((ch - lo) * scale, 0.0, 255.0).astype("uint8")
    return out


def _encode_png(arr) -> bytes:
    """(H, W) grayscale, (H, W, 3) RGB, or (H, W, 4) RGBA → PNG bytes."""
    import numpy as np
    from PIL import Image

    a = np.asarray(arr)
    if 0 in a.shape:
        raise SourceDecodeError("cannot encode an empty region")
    if a.dtype != np.uint8:
        a = a.astype("uint8")
    mode = "L" if a.ndim == 2 else ("RGBA" if a.shape[-1] == 4 else "RGB")
    buf = io.BytesIO()
    Image.fromarray(a, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _resize_nearest(array: Any, height: int, width: int):
    """Deterministic nearest-neighbor resize shared by filtered color and IDs."""
    import numpy as np

    source = np.asarray(array)
    if source.ndim < 2 or source.shape[0] <= 0 or source.shape[1] <= 0:
        raise SourceDecodeError("cannot resize an empty feature preview")
    height, width = max(1, int(height)), max(1, int(width))
    if source.shape[:2] == (height, width):
        return np.ascontiguousarray(source)
    y_index = np.minimum(
        source.shape[0] - 1,
        np.floor((np.arange(height, dtype="float64") + 0.5) * source.shape[0] / height),
    ).astype("int64")
    x_index = np.minimum(
        source.shape[1] - 1,
        np.floor((np.arange(width, dtype="float64") + 0.5) * source.shape[1] / width),
    ).astype("int64")
    return np.ascontiguousarray(source[y_index[:, None], x_index[None, :]])


def _feature_mask_rgba(image: Any, identities: Any, selected: tuple[int, ...]):
    """Apply global raw-ID equality after target normalization."""
    import numpy as np

    rgb = np.asarray(image, dtype="uint8")
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    rgb = rgb[..., :3]
    ids = np.asarray(identities)
    if ids.shape != rgb.shape[:2]:
        raise ImageRequestError("unsupported: FeatureIds and target delivery grids do not match")
    mask = np.isin(ids, np.asarray(selected, dtype="uint64"))
    rgba = np.zeros((*rgb.shape[:2], 4), dtype="uint8")
    rgba[mask, :3] = rgb[mask]
    rgba[mask, 3] = 255
    return rgba


def _volume_context(path: str, dataset_path: str):
    """Open + resolve + interpret a dataset for a preview render. Raises
    :class:`ImageRequestError` if the dataset is not a renderable volume."""
    h5 = _open(path)
    try:
        dset = _resolve_dataset(h5, dataset_path)
        dt = dset.dtype
        shape = _shape(dset)
        name = dataset_path.rsplit("/", 1)[-1] or dataset_path
        if not _is_numeric_dtype(dt):
            raise ImageRequestError(
                "unsupported: dataset is not numeric and cannot be rendered as an image"
            )
        shallow = _classify_shallow(name, dt, shape)
        if _semantic_role(name, shallow or "") in {"feature_ids", "euler_angles", "ipf_colors"}:
            try:
                registration = _resolve_feature_registration(
                    h5,
                    dataset_path,
                    target=dset,
                    target_kind=shallow,
                )
                exact_kind = {
                    "feature_ids": "label_volume",
                    "euler_angles": "vector_volume",
                    "ipf_colors": "rgb_volume",
                }[registration["target_role"]]
                return h5, dset, dt, registration["target_volume"], exact_kind
            except ImageRequestError:
                pass
        vol = _interpret_volume(shape, dt)
        if vol is None:
            raise ImageRequestError(
                "unsupported: dataset shape cannot be rendered as a preview volume"
            )
        # Refine kind for label detection (small integer sample).
        integer_unique = None
        if _is_integer_dtype(dt):
            s = _strided_sample(dset, vol, 0, min(SAMPLE_MAX_VALUES, 200_000))
            integer_unique = _sample_statistics(s, dt).get("unique_values")
        kind = _refine_preview_kind(shallow, dt, vol, name, integer_unique)
        return h5, dset, dt, vol, kind
    except Exception:
        _safe_close(h5)
        raise


def thumbnail_png(path: str, *, max_size: int = 512) -> bytes:
    """Grid thumbnail for an HDF5-data file: the default dataset's mid-Z preview
    slice, bounded to ``max_size`` on the long edge. Raises
    :class:`ImageRequestError` when the file holds no renderable dataset
    (tables/scalars only), so the grid falls back to its icon."""
    from PIL import Image

    dataset_path = default_dataset_path(path)
    if not dataset_path:
        raise ImageRequestError("no renderable dataset in HDF5 file (unsupported for preview)")
    png = slice_png(path, dataset_path)
    img = Image.open(io.BytesIO(png))
    img.load()
    width, height = img.size
    long_edge = max(width, height)
    if long_edge <= max_size:
        return png
    scale = max_size / long_edge
    resized = img.resize(
        (max(1, round(width * scale)), max(1, round(height * scale))), Image.BILINEAR
    )
    buf = io.BytesIO()
    resized.save(buf, format="PNG")
    return buf.getvalue()


def slice_png(
    path: str,
    dataset_path: str,
    *,
    axis: str = "z",
    index: int | None = None,
    component: int = 0,
    feature_ids: str | None = None,
) -> bytes:
    """One preview slice as PNG. ``index`` is a preview-grid index (clamped, never 500)."""
    selected = _feature_filter_ids(feature_ids)
    h5, dset, dt, vol, kind = _volume_context(path, dataset_path)
    try:
        axis = axis if axis in ("z", "y", "x") else "z"
        pdim = {"z": vol["pz"], "y": vol["py"], "x": vol["px"]}[axis]
        if index is None:
            index = pdim // 2
        rgb = kind == "rgb_volume"
        component = _atlas_component_index(component, vol, kind)
        plane = _read_preview_plane(dset, vol, axis, int(index), component, rgb=rgb)
        if kind == "label_volume":
            img = _label_to_rgb(plane)
        elif kind == "rgb_volume":
            img = _rgb_to_uint8(plane)
        else:  # scalar_volume / vector_volume(component)
            lo, hi = _global_window(path, dset, dataset_path, vol, component)
            img = _window_to_uint8(plane, lo, hi)
        if selected is not None:
            registration = _resolve_feature_registration(
                h5,
                dataset_path,
                target=dset,
                target_kind=kind,
            )
            identity_plane = (
                plane
                if _object_address(registration["identity"]) == _object_address(dset)
                else _read_preview_plane(
                    registration["identity"],
                    registration["identity_volume"],
                    axis,
                    int(index),
                    0,
                    rgb=False,
                )
            )
            _validate_feature_identity_values(identity_plane)
            img = _feature_mask_rgba(img, identity_plane, selected)
        return _encode_png(img)
    finally:
        _safe_close(h5)


def atlas_png(
    path: str,
    dataset_path: str,
    *,
    component: int = 0,
    feature_ids: str | None = None,
    **_ignored: Any,
) -> bytes:
    """The Z-atlas mosaic PNG matching the summary's ``atlas_scheme``.

    ``component`` selects the scalar component for vector volumes. Display-only
    extras (enhancement/fusion_method/negative/channels) remain accepted no-ops for
    compatibility with the shared atlas URL surface.
    """
    import numpy as np
    from PIL import Image

    selected = _feature_filter_ids(feature_ids)
    h5, dset, dt, vol, kind = _volume_context(path, dataset_path)
    try:
        component = _atlas_component_index(component, vol, kind)
        pz, py, px = vol["pz"], vol["py"], vol["px"]
        scheme = _atlas_scheme(px, py, pz)
        cols, rows = scheme["columns"], scheme["rows"]
        cell_w, cell_h = scheme["slice_width"], scheme["slice_height"]
        channels = 4 if selected is not None else 3
        atlas = np.zeros((cell_h * rows, cell_w * cols, channels), dtype="uint8")
        lo, hi = (
            _global_window(path, dset, dataset_path, vol, component)
            if kind not in ("label_volume", "rgb_volume")
            else (0.0, 1.0)
        )
        dataset_name = dataset_path.rsplit("/", 1)[-1] or dataset_path
        preserve_voxel_colors = (
            kind == "label_volume" or _semantic_role(dataset_name, kind) == "ipf_colors"
        )
        registration = None
        if selected is not None:
            registration = _resolve_feature_registration(
                h5,
                dataset_path,
                target=dset,
                target_kind=kind,
            )
        for z in range(pz):
            plane = _read_preview_plane(dset, vol, "z", z, component, rgb=(kind == "rgb_volume"))
            if kind == "label_volume":
                cell = _label_to_rgb(plane)
            elif kind == "rgb_volume":
                cell = _rgb_to_uint8(plane)
            else:
                gray = _window_to_uint8(plane, lo, hi)
                cell = np.stack([gray, gray, gray], axis=-1)
            if selected is not None and registration is not None:
                # Normalize the target first, then map both target and identities
                # through one deterministic nearest-neighbor delivery grid.
                cell = _resize_nearest(cell, cell_h, cell_w)
                identity = (
                    plane
                    if _object_address(registration["identity"]) == _object_address(dset)
                    else _read_preview_plane(
                        registration["identity"],
                        registration["identity_volume"],
                        "z",
                        z,
                        0,
                        rgb=False,
                    )
                )
                _validate_feature_identity_values(identity)
                identity = _resize_nearest(identity, cell_h, cell_w)
                cell = _feature_mask_rgba(cell, identity, selected)
            elif cell.shape[0] != cell_h or cell.shape[1] != cell_w:
                # Labels and IPF colors encode exact per-voxel identities/orientations.
                # Bilinear resizing would invent categorical labels or orientation
                # colors that do not occur in the source field.
                if preserve_voxel_colors:
                    cell = _resize_nearest(cell, cell_h, cell_w)
                else:
                    cell = np.asarray(
                        Image.fromarray(cell).resize((cell_w, cell_h), Image.Resampling.BILINEAR),
                        dtype="uint8",
                    )
            r, c = divmod(z, cols)
            atlas[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w, :] = cell
        buf = io.BytesIO()
        Image.fromarray(atlas, mode="RGBA" if selected is not None else "RGB").save(
            buf, format="PNG"
        )
        return buf.getvalue()
    finally:
        _safe_close(h5)


def _validate_feature_identity_values(values: Any) -> tuple[int, int]:
    import numpy as np

    array = np.asarray(values)
    if array.size == 0:
        return (0, 0)
    minimum = int(array.min())
    maximum = int(array.max())
    if minimum < 0 or maximum > FEATURE_ID_UINT32_MAX:
        raise ImageRequestError("unsupported: FeatureIds contains values outside uint32")
    return minimum, maximum


def scalar_volume(path: str, dataset_path: str, *, channel: int = 0) -> dict[str, Any]:
    """Raw voxel buffer + ``x-volume-*`` metadata for the GPU volume renderer. The
    preview grid is downsampled to :data:`PREVIEW_MAX_VOXELS`; ``raw_min``/``raw_max``
    are the sampled data range so windowing works."""
    import numpy as np

    h5, dset, dt, vol, kind = _volume_context(path, dataset_path)
    try:
        arr = _read_preview_volume(dset, vol, channel)
        if arr.ndim != 3:
            arr = np.atleast_3d(arr)
        raw_min = float(arr.min()) if arr.size else 0.0
        raw_max = float(arr.max()) if arr.size else 1.0
        if not raw_max > raw_min:
            raw_max = raw_min + 1.0
        return {
            "data": np.ascontiguousarray(arr, dtype="float32").tobytes(),
            "width": int(arr.shape[2]),
            "height": int(arr.shape[1]),
            "depth": int(arr.shape[0]),
            "dtype": "float32",
            "bytes_per_voxel": 4,
            "raw_min": raw_min,
            "raw_max": raw_max,
            # Identity rescale: HDF5 scalar arrays are used as raw values (no
            # NIfTI-style scl_slope/scl_inter header). The scalar-volume envelope
            # in imaging/service.py requires both keys, so emit the identity pair.
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "channel": operator.index(channel),
            "t": 0,
            "source_width": int(vol["x"]),
            "source_height": int(vol["y"]),
            "source_depth": int(vol["z"]),
            "downsample_x": int(vol["sx"]),
            "downsample_y": int(vol["sy"]),
            "downsample_z": int(vol["sz"]),
            "preview_policy": "stride-v1",
        }
    finally:
        _safe_close(h5)
