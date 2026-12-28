"""Slices, thumbnails, atlases and scalar volumes of a dataset."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ultra_deepagents.imaging.atlas import atlas_layout, compose_atlas, fit_cell
from ultra_deepagents.imaging.engine_api import XYZ, ScalarPlan, ScalarVolume, shown_plane
from ultra_deepagents.imaging.errors import ImageRequestError, SourceDecodeError
from ultra_deepagents.imaging.hdf5.attrs import _is_integer_dtype, _is_numeric_dtype
from ultra_deepagents.imaging.hdf5.dream3d_features import (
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
    _classify_shallow,
    _global_window,
    _interpret_volume,
    _read_preview_plane,
    _read_preview_volume,
    _refine_preview_kind,
    _sample_statistics,
    _strided_sample,
)
from ultra_deepagents.imaging.pixels import encode_png, shrink, value_range, window_to_uint8


def _label_to_rgb(plane: Any) -> Any:
    """Deterministic categorical palette: label→distinct color, background(0)→black."""
    p = np.asarray(plane).astype("int64")
    r = ((p * 131 + 53) % 256).astype("uint8")
    g = ((p * 197 + 97) % 256).astype("uint8")
    b = ((p * 251 + 149) % 256).astype("uint8")
    out = np.stack([r, g, b], axis=-1)
    out[p == 0] = 0
    return out


def _rgb_to_uint8(plane: Any) -> Any:
    """Stored colors as they are. If they are not bytes, each is stretched over its own values."""
    if plane.dtype == np.uint8:
        return plane
    colors = np.moveaxis(plane, -1, 0).astype("float32")
    return np.moveaxis(window_to_uint8(colors, [value_range(color) for color in colors]), 0, -1)


def _resize_nearest(array: Any, height: int, width: int):
    """Deterministic nearest-neighbor resize shared by filtered color and IDs."""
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


def _volume_context(path: str, dataset_path: str) -> tuple[Any, Any, dict[str, Any], str]:
    """Open + resolve + interpret a dataset for a preview render: the open file, the dataset, its
    preview grid and what it shows. Raises :class:`ImageRequestError` if the dataset is not a
    renderable volume."""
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
                return h5, dset, registration["target_volume"], exact_kind
            except ImageRequestError:
                pass
        vol = _interpret_volume(shape)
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
        return h5, dset, vol, kind
    except Exception:
        _safe_close(h5)
        raise


def _painter(dset: Any, vol: dict[str, Any], kind: str, component: int) -> Callable[[Any], Any]:
    """How to turn a preview plane into a picture: labels get a color each, stored colors stay,
    and values are grey, over one window for the whole volume."""
    if kind == "label_volume":
        return _label_to_rgb
    if kind == "rgb_volume":
        return _rgb_to_uint8
    window = _global_window(dset, vol, component)
    return lambda plane: window_to_uint8(plane[np.newaxis], [window])[0]


def _identity_plane(
    registration: dict[str, Any], dset: Any, plane: Any, axis: str, index: int
) -> Any:
    """The feature that each voxel of ``plane`` belongs to; the plane itself can say it."""
    identity = registration["identity"]
    if _object_address(identity) != _object_address(dset):
        volume = registration["identity_volume"]
        plane = _read_preview_plane(identity, volume, axis, index, 0, rgb=False)
    _validate_feature_identity_values(plane)
    return plane


def slice_png(
    path: str,
    dataset_path: str,
    *,
    axis: str = "z",
    index: int | None = None,
    component: int = 0,
    feature_ids: str | None = None,
    max_size: int | None = None,
) -> bytes:
    """One preview slice as PNG, at most ``max_size`` pixels high and wide. ``index`` is a
    preview-grid index (clamped, never 500)."""
    selected = _feature_filter_ids(feature_ids)
    h5, dset, vol, kind = _volume_context(path, dataset_path)
    try:
        axis = axis if axis in ("z", "y", "x") else "z"
        component = _atlas_component_index(component, vol, kind)
        index = shown_plane(index, vol[f"p{axis}"])
        plane = _read_preview_plane(dset, vol, axis, index, component, rgb=kind == "rgb_volume")
        picture = _painter(dset, vol, kind, component)(plane)
        if selected is not None:
            registration = _resolve_feature_registration(
                h5, dataset_path, target=dset, target_kind=kind
            )
            identities = _identity_plane(registration, dset, plane, axis, index)
            picture = _feature_mask_rgba(picture, identities, selected)
        return encode_png(picture if max_size is None else shrink(picture, max_size))
    finally:
        _safe_close(h5)


def thumbnail_png(path: str, *, max_size: int = 512) -> bytes:
    """The middle slice of the dataset that a file opens with. A file without one, with tables
    and single numbers only, is refused, and the library shows an icon."""
    dataset_path = default_dataset_path(path)
    if not dataset_path:
        raise ImageRequestError("no renderable dataset in HDF5 file (unsupported for preview)")
    return slice_png(path, dataset_path, max_size=max_size)


def atlas_png(
    path: str,
    dataset_path: str,
    *,
    component: int = 0,
    feature_ids: str | None = None,
) -> bytes:
    """All slices of the preview grid as one PNG, laid out as the summary's ``atlas_scheme``."""
    selected = _feature_filter_ids(feature_ids)
    h5, dset, vol, kind = _volume_context(path, dataset_path)
    try:
        component = _atlas_component_index(component, vol, kind)
        layout = atlas_layout(vol["px"], vol["py"], vol["pz"])
        width, height = layout["slice_width"], layout["slice_height"]
        paint = _painter(dset, vol, kind, component)
        # Every label and every orientation color means something. The mean of two of them would
        # be a third one that the file does not have.
        name = dataset_path.rsplit("/", 1)[-1] or dataset_path
        exact = kind == "label_volume" or _semantic_role(name, kind) == "ipf_colors"
        registration = None
        if selected is not None:
            registration = _resolve_feature_registration(
                h5, dataset_path, target=dset, target_kind=kind
            )
        cells = []
        for z in range(vol["pz"]):
            plane = _read_preview_plane(dset, vol, "z", z, component, rgb=kind == "rgb_volume")
            cell = paint(plane)
            if cell.ndim == 2:
                cell = np.stack([cell] * 3, axis=-1)
            if selected is not None and registration is not None:
                # The picture and the ids are reduced alike, so that they still belong together.
                identities = _identity_plane(registration, dset, plane, "z", z)
                cell = _feature_mask_rgba(
                    _resize_nearest(cell, height, width),
                    _resize_nearest(identities, height, width),
                    selected,
                )
            elif exact:
                cell = _resize_nearest(cell, height, width)
            else:
                cell = fit_cell(cell, width, height)
            cells.append(cell)
        return compose_atlas(cells, layout["columns"], layout["rows"])
    finally:
        _safe_close(h5)


def _validate_feature_identity_values(values: Any) -> tuple[int, int]:
    array = np.asarray(values)
    if array.size == 0:
        return (0, 0)
    minimum = int(array.min())
    maximum = int(array.max())
    if minimum < 0 or maximum > FEATURE_ID_UINT32_MAX:
        raise ImageRequestError("unsupported: FeatureIds contains values outside uint32")
    return minimum, maximum


def scalar_volume(path: str, dataset_path: str, *, channel: int = 0) -> ScalarVolume:
    """The voxels of the preview grid for the 3D view."""
    h5, dset, vol, _kind = _volume_context(path, dataset_path)
    try:
        voxels = _read_preview_volume(dset, vol, channel)
    finally:
        _safe_close(h5)
    raw_min, raw_max = value_range(voxels)
    plan = ScalarPlan(
        channel=channel,
        t=0,
        source_size=XYZ(vol["x"], vol["y"], vol["z"]),
        downsample=XYZ(vol["sx"], vol["sy"], vol["sz"]),
        dtype="float32",
        sampling="box",
        preview_policy="stride-v1",
    )
    # A range is never empty, so that the values can be stretched over it.
    return ScalarVolume(
        plan, voxels.tobytes(), raw_min, raw_max if raw_max > raw_min else raw_min + 1.0
    )
