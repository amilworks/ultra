"""Histograms and table previews of a dataset."""

from __future__ import annotations

import math
import operator
from typing import Any

from ultra_deepagents.imaging.errors import ImageRequestError
from ultra_deepagents.imaging.hdf5.attrs import (
    _compound_row_to_dict,
    _dtype_str,
    _fmt_num,
    _is_compound,
    _is_integer_dtype,
    _is_numeric_dtype,
    _is_string_dtype,
    _num,
    _to_jsonable,
)
from ultra_deepagents.imaging.hdf5.limits import (
    DISCRETE_MAX_LABELS,
    HISTOGRAM_MAX_BINS,
    SAMPLE_MAX_VALUES,
    TABLE_CHART_MAX_ROWS,
    TABLE_MAX_ROWS,
)
from ultra_deepagents.imaging.hdf5.links import _open, _resolve_dataset, _safe_close
from ultra_deepagents.imaging.hdf5.reading import _read, _shape
from ultra_deepagents.imaging.hdf5.volume import (
    _atlas_component_index,
    _classify_shallow,
    _component_labels,
    _interpret_volume,
    _strided_sample,
)


def dataset_histogram(
    path: str, dataset_path: str, *, component: int = 0, bins: int = 24, file_id: str = ""
) -> dict[str, Any]:
    import numpy as np

    bins = max(8, min(int(bins or 24), HISTOGRAM_MAX_BINS))
    h5 = _open(path)
    try:
        dset = _resolve_dataset(h5, dataset_path)
        dt = dset.dtype
        shape = _shape(dset)
        name = dataset_path.rsplit("/", 1)[-1] or dataset_path
        if not _is_numeric_dtype(dt):
            raise ImageRequestError("unsupported: cannot histogram a non-numeric dataset")
        vol = _interpret_volume(shape, dt) if len(shape) >= 2 else None
        shallow = _classify_shallow(name, dt, shape)
        if vol is not None:
            if shallow is None:
                raise ImageRequestError("unsupported: dataset preview kind is unavailable")
            component = _atlas_component_index(component, vol, shallow)
        else:
            if isinstance(component, bool):
                raise ImageRequestError("unsupported: histogram component must be an integer")
            try:
                component = operator.index(component)
            except TypeError as exc:
                raise ImageRequestError(
                    "unsupported: histogram component must be an integer"
                ) from exc
            if component != 0:
                raise ImageRequestError(
                    "unsupported: histogram component selection requires a vector dataset"
                )
        sample = _strided_sample(dset, vol, component, SAMPLE_MAX_VALUES)
        sample = sample[np.isfinite(sample)] if sample.size else sample
        sample_count = int(sample.size)
        component_labels = (
            _component_labels(name, vol["comp"]) if (vol and shallow == "vector_volume") else []
        )
        component_label = (
            component_labels[component] if 0 <= component < len(component_labels) else None
        )

        out_bins: list[dict[str, Any]] = []
        discrete = False
        vmin = None
        vmax = None
        if sample_count == 0:
            pass
        elif _is_integer_dtype(dt):
            uniq, counts = np.unique(sample.astype("int64"), return_counts=True)
            if uniq.size <= max(bins, DISCRETE_MAX_LABELS):
                discrete = True
                vmin = float(uniq.min())
                vmax = float(uniq.max())
                for value, count in zip(uniq.tolist(), counts.tolist()):
                    out_bins.append(
                        {
                            "label": str(value),
                            "start": float(value),
                            "end": float(value),
                            "count": int(count),
                        }
                    )
            else:
                out_bins, vmin, vmax = _continuous_bins(sample, bins, np)
        else:
            out_bins, vmin, vmax = _continuous_bins(sample, bins, np)

        return {
            "file_id": file_id,
            "dataset_path": dataset_path,
            "preview_kind": shallow,
            "component_index": int(component) if component_labels else None,
            "component_label": component_label,
            "sample_count": sample_count,
            "discrete": bool(discrete),
            "min": vmin,
            "max": vmax,
            "bins": out_bins,
        }
    finally:
        _safe_close(h5)


def _continuous_bins(sample, bins: int, np):
    lo = float(sample.min())
    hi = float(sample.max())
    if not hi > lo:
        hi = lo + 1.0
    counts, edges = np.histogram(sample, bins=bins, range=(lo, hi))
    out: list[dict[str, Any]] = []
    for i in range(len(counts)):
        start = float(edges[i])
        end = float(edges[i + 1])
        mid = (start + end) / 2.0
        out.append({"label": _fmt_num(mid), "start": start, "end": end, "count": int(counts[i])})
    return out, lo, hi


def table_preview(
    path: str, dataset_path: str, *, offset: int = 0, limit: int = 12, file_id: str = ""
) -> dict[str, Any]:
    import numpy as np

    offset = max(0, int(offset))
    limit = max(1, min(int(limit), TABLE_MAX_ROWS))
    h5 = _open(path)
    try:
        dset = _resolve_dataset(h5, dataset_path)
        dt = dset.dtype
        shape = _shape(dset)
        name = dataset_path.rsplit("/", 1)[-1] or dataset_path

        if _is_compound(dt):
            columns, rows, total_rows, total_columns, charts = _compound_table(
                dset, dt, offset, limit, np
            )
            preview_kind = "table"
        elif _is_string_dtype(dt):
            columns, rows, total_rows, total_columns, charts = _string_table(
                dset, shape, offset, limit
            )
            preview_kind = "table"
        elif _is_numeric_dtype(dt) and len(shape) == 1:
            columns, rows, total_rows, total_columns, charts = _series_table(
                dset, name, offset, limit, np
            )
            preview_kind = "series"
        elif _is_numeric_dtype(dt) and len(shape) == 2:
            columns, rows, total_rows, total_columns, charts = _matrix_table(
                dset, shape, offset, limit, np
            )
            preview_kind = "table"
        else:
            raise ImageRequestError("unsupported: dataset is not tabular")

        return {
            "file_id": file_id,
            "dataset_path": dataset_path,
            "preview_kind": preview_kind,
            # Echo the offset the window actually started at (the FE's pagination
            # math — next offset, "Rows a-b of N", Next-enabled — trusts these
            # echoed values, so a beyond-end request must clamp, not echo raw).
            "offset": min(offset, int(total_rows)),
            "limit": limit,
            "total_rows": int(total_rows),
            "total_columns": int(total_columns),
            "columns": columns,
            "rows": rows,
            "charts": charts,
        }
    finally:
        _safe_close(h5)


def _compound_table(dset, dt, offset, limit, np):
    names = list(dt.names)
    total_rows = int(dset.shape[0]) if dset.shape else 0
    lo = min(offset, total_rows)
    hi = min(lo + limit, total_rows)
    block = _read(dset, (slice(lo, hi),)) if total_rows else np.zeros(0, dtype=dt)
    columns = []
    numeric_fields: list[str] = []
    for fname in names:
        fdt = dt.fields[fname][0]
        numeric = _is_numeric_dtype(fdt)
        if numeric:
            numeric_fields.append(fname)
        columns.append(
            {
                "key": str(fname),
                "label": str(fname),
                "dtype": _dtype_str(fdt),
                "numeric": bool(numeric),
            }
        )
    rows = []
    for i, r in enumerate(block):
        row = _compound_row_to_dict(dt, r)
        row["row_index"] = lo + i
        rows.append(row)
    charts = _compound_charts(dset, dt, numeric_fields, total_rows, np)
    return columns, rows, total_rows, len(names), charts


def _compound_charts(dset, dt, numeric_fields, total_rows, np):
    charts: list[dict[str, Any]] = []
    if not numeric_fields or total_rows == 0:
        return charts
    step = max(1, math.ceil(total_rows / TABLE_CHART_MAX_ROWS))
    try:
        block = _read(dset, (slice(None, None, step),))
    except Exception:  # noqa: BLE001
        return charts
    # Histogram of the first numeric field.
    f0 = numeric_fields[0]
    try:
        vals = np.asarray(block[f0], dtype="float64").ravel()
        vals = vals[np.isfinite(vals)]
        if vals.size:
            counts, edges = np.histogram(vals, bins=min(24, max(8, int(math.sqrt(vals.size)))))
            data = [
                {"label": _fmt_num((edges[i] + edges[i + 1]) / 2), "count": int(counts[i])}
                for i in range(len(counts))
            ]
            charts.append(
                {
                    "kind": "histogram",
                    "title": f"{f0} distribution",
                    "description": None,
                    "x_key": "label",
                    "y_key": "count",
                    "data": data,
                }
            )
    except Exception:  # noqa: BLE001
        pass
    # Scatter of the first two numeric fields.
    if len(numeric_fields) >= 2:
        f1 = numeric_fields[1]
        try:
            xs = np.asarray(block[f0], dtype="float64").ravel()
            ys = np.asarray(block[f1], dtype="float64").ravel()
            n = min(xs.size, ys.size, 1000)
            data = [
                {f0: _num(xs[i]), "value": _num(ys[i])}
                for i in range(n)
                if math.isfinite(xs[i]) and math.isfinite(ys[i])
            ]
            if data:
                charts.append(
                    {
                        "kind": "scatter",
                        "title": f"{f0} vs {f1}",
                        "description": None,
                        "x_key": f0,
                        "y_key": "value",
                        "data": data,
                    }
                )
        except Exception:  # noqa: BLE001
            pass
    return charts


def _string_table(dset, shape, offset, limit):
    total_rows = int(shape[0]) if shape else 0
    lo = min(offset, total_rows)
    hi = min(lo + limit, total_rows)
    rows = []
    if total_rows:
        block = _read(dset, (slice(lo, hi),))
        for i, v in enumerate(block):
            text = v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)
            rows.append({"value": text, "row_index": lo + i})
    columns = [{"key": "value", "label": "Value", "dtype": "string", "numeric": False}]
    return columns, rows, total_rows, 1, []


def _series_table(dset, name, offset, limit, np):
    total_rows = int(dset.shape[0])
    lo = min(offset, total_rows)
    hi = min(lo + limit, total_rows)
    block = np.asarray(_read(dset, (slice(lo, hi),))) if total_rows else np.zeros(0)
    key = "value"
    rows = [{key: _to_jsonable(block[i]), "row_index": lo + i} for i in range(block.shape[0])]
    columns = [
        {"key": key, "label": name or "Value", "dtype": _dtype_str(dset.dtype), "numeric": True}
    ]
    # Histogram chart over a bounded sample of the whole series.
    charts: list[dict[str, Any]] = []
    step = max(1, math.ceil(total_rows / TABLE_CHART_MAX_ROWS)) if total_rows else 1
    try:
        sample = np.asarray(_read(dset, (slice(None, None, step),)), dtype="float64").ravel()
        sample = sample[np.isfinite(sample)]
        if sample.size:
            counts, edges = np.histogram(sample, bins=min(24, max(8, int(math.sqrt(sample.size)))))
            data = [
                {"label": _fmt_num((edges[i] + edges[i + 1]) / 2), "count": int(counts[i])}
                for i in range(len(counts))
            ]
            charts.append(
                {
                    "kind": "histogram",
                    "title": f"{name or 'Series'} distribution",
                    "description": None,
                    "x_key": "label",
                    "y_key": "count",
                    "data": data,
                }
            )
    except Exception:  # noqa: BLE001
        pass
    return columns, rows, total_rows, 1, charts


def _matrix_table(dset, shape, offset, limit, np):
    total_rows = int(shape[0])
    total_columns = int(shape[1])
    ncols = min(total_columns, 32)  # cap displayed columns
    lo = min(offset, total_rows)
    hi = min(lo + limit, total_rows)
    window = (slice(lo, hi), slice(ncols))
    block = np.asarray(_read(dset, window)) if total_rows else np.zeros((0, ncols))
    columns = [
        {"key": f"c{j}", "label": f"[{j}]", "dtype": _dtype_str(dset.dtype), "numeric": True}
        for j in range(ncols)
    ]
    rows = []
    for i in range(block.shape[0]):
        row = {f"c{j}": _to_jsonable(block[i, j]) for j in range(ncols)}
        row["row_index"] = lo + i
        rows.append(row)
    return columns, rows, total_rows, total_columns, []
