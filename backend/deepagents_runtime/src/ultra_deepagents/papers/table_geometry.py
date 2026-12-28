"""Where the cells of a table are on the page: large enough to read, and not on top of each other."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from ultra_deepagents.papers.table_parts import (
    PixelBBox,
    QwenInferenceBinding,
    SourceBinding,
    TableCell,
    TableGrid,
)
from ultra_deepagents.papers.table_values import _fail

MIN_EFFECTIVE_CELL_WIDTH_PX = 12.0
MIN_EFFECTIVE_CELL_HEIGHT_PX = 8.0
MAX_IMPLAUSIBLE_CELL_OVERLAP = 0.80
# Exact rectangle-overlap candidates are bounded even for adversarial layouts. The
# sweep/interval index is O((n + k) log n), where k is the number of actual 2-D
# intersections, and ordinary rectangular tables have k=0. Highly pathological but
# non-rejecting layouts fail closed instead of consuming quadratic time.
MAX_CELL_GEOMETRY_CANDIDATES = 2_000_000


def _bbox_intersection_over_min_area(left: PixelBBox, right: PixelBBox) -> float:
    width = max(0.0, min(left.x1, right.x1) - max(left.x0, right.x0))
    height = max(0.0, min(left.y1, right.y1) - max(left.y0, right.y0))
    if width == 0.0 or height == 0.0:
        return 0.0
    left_area = (left.x1 - left.x0) * (left.y1 - left.y0)
    right_area = (right.x1 - right.x0) * (right.y1 - right.y0)
    return width * height / min(left_area, right_area)


@dataclass(slots=True)
class _YIntervalNode:
    """One deterministic treap node for active y-interval intersection queries."""

    key: tuple[float, int]
    y1: float
    cell: TableCell
    priority: int
    max_y1: float
    left: _YIntervalNode | None = None
    right: _YIntervalNode | None = None


def _interval_priority(index: int) -> int:
    """Return a deterministic splitmix64 priority with no adversarial sorted-key shape."""

    value = (index + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return value ^ (value >> 31)


def _refresh_interval_node(node: _YIntervalNode) -> _YIntervalNode:
    node.max_y1 = max(
        node.y1,
        node.left.max_y1 if node.left is not None else -math.inf,
        node.right.max_y1 if node.right is not None else -math.inf,
    )
    return node


def _rotate_interval_right(root: _YIntervalNode) -> _YIntervalNode:
    child = root.left
    assert child is not None
    root.left = child.right
    child.right = _refresh_interval_node(root)
    return _refresh_interval_node(child)


def _rotate_interval_left(root: _YIntervalNode) -> _YIntervalNode:
    child = root.right
    assert child is not None
    root.right = child.left
    child.left = _refresh_interval_node(root)
    return _refresh_interval_node(child)


def _insert_interval(
    root: _YIntervalNode | None,
    node: _YIntervalNode,
) -> _YIntervalNode:
    if root is None:
        return node
    if node.key < root.key:
        root.left = _insert_interval(root.left, node)
        if root.left.priority < root.priority:
            return _rotate_interval_right(root)
    else:
        root.right = _insert_interval(root.right, node)
        if root.right.priority < root.priority:
            return _rotate_interval_left(root)
    return _refresh_interval_node(root)


def _merge_intervals(
    left: _YIntervalNode | None,
    right: _YIntervalNode | None,
) -> _YIntervalNode | None:
    if left is None:
        return right
    if right is None:
        return left
    if left.priority < right.priority:
        left.right = _merge_intervals(left.right, right)
        return _refresh_interval_node(left)
    right.left = _merge_intervals(left, right.left)
    return _refresh_interval_node(right)


def _delete_interval(
    root: _YIntervalNode | None,
    key: tuple[float, int],
) -> _YIntervalNode | None:
    if root is None:
        return None
    if key < root.key:
        root.left = _delete_interval(root.left, key)
        return _refresh_interval_node(root)
    if key > root.key:
        root.right = _delete_interval(root.right, key)
        return _refresh_interval_node(root)
    return _merge_intervals(root.left, root.right)


def _iter_y_intersections(
    root: _YIntervalNode | None,
    *,
    y0: float,
    y1: float,
) -> Sequence[TableCell]:
    """Return active cells whose open y-interval intersects ``(y0, y1)``."""

    if root is None:
        return ()
    matches: list[TableCell] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.left is not None and node.left.max_y1 > y0:
            stack.append(node.left)
        if node.key[0] < y1 and node.y1 > y0:
            matches.append(node.cell)
        if node.right is not None and node.key[0] < y1:
            stack.append(node.right)
    return matches


def _reject_implausible_cell_overlaps(located: Sequence[TableCell]) -> None:
    """Reject the same >80% overlaps using a bounded plane sweep."""

    indexed = sorted(
        enumerate(located),
        key=lambda item: (
            cast(PixelBBox, item[1].bbox_px).x0,
            cast(PixelBBox, item[1].bbox_px).x1,
            cast(PixelBBox, item[1].bbox_px).y0,
            cast(PixelBBox, item[1].bbox_px).y1,
            item[0],
        ),
    )
    active_by_x1: list[tuple[float, int, tuple[float, int]]] = []
    active_y: _YIntervalNode | None = None
    candidate_count = 0
    for index, cell in indexed:
        bbox = cast(PixelBBox, cell.bbox_px)
        while active_by_x1 and active_by_x1[0][0] <= bbox.x0:
            _x1, _expired_index, expired_key = heapq.heappop(active_by_x1)
            active_y = _delete_interval(active_y, expired_key)

        for other in _iter_y_intersections(active_y, y0=bbox.y0, y1=bbox.y1):
            other_bbox = cast(PixelBBox, other.bbox_px)
            if _bbox_intersection_over_min_area(other_bbox, bbox) > MAX_IMPLAUSIBLE_CELL_OVERLAP:
                _fail(
                    "implausible_cell_overlap",
                    "$.table.cells",
                    f"cells {other.coordinate!r} and {cell.coordinate!r} substantially overlap",
                )
            candidate_count += 1
            if candidate_count > MAX_CELL_GEOMETRY_CANDIDATES:
                _fail(
                    "cell_geometry_complexity_exceeded",
                    "$.table.cells",
                    "cell-location intersection candidates exceed the bounded geometry budget",
                )

        key = (bbox.y0, index)
        active_y = _insert_interval(
            active_y,
            _YIntervalNode(
                key=key,
                y1=bbox.y1,
                cell=cell,
                priority=_interval_priority(index),
                max_y1=bbox.y1,
            ),
        )
        heapq.heappush(active_by_x1, (bbox.x1, index, key))


def _validate_cell_geometry(
    table: TableGrid,
    *,
    source: SourceBinding,
    inference: QwenInferenceBinding,
) -> None:
    located = [cell for cell in table.cells if cell.bbox_px is not None]
    bbox_owner: dict[tuple[float, ...], tuple[str, str]] = {}
    for cell in located:
        assert cell.bbox_px is not None
        key = tuple(cell.bbox_px.as_list())
        if key in bbox_owner:
            _fail(
                "duplicate_cell_bbox",
                "$.table.cells",
                f"cells {bbox_owner[key]!r} and {cell.coordinate!r} have identical locations",
            )
        bbox_owner[key] = cell.coordinate
    _reject_implausible_cell_overlaps(located)

    by_coordinate = {cell.coordinate: cell for cell in table.cells}
    for row in table.rows:
        previous_center: float | None = None
        for column in table.columns:
            bbox = by_coordinate[(row.row_id, column.column_id)].bbox_px
            if bbox is None:
                continue
            center = (bbox.x0 + bbox.x1) / 2.0
            if previous_center is not None and center <= previous_center:
                _fail(
                    "cell_column_order_mismatch",
                    "$.table.cells",
                    f"cell x-order contradicts declared column order in row {row.row_id!r}",
                )
            previous_center = center
    for column in table.columns:
        previous_center = None
        for row in table.rows:
            bbox = by_coordinate[(row.row_id, column.column_id)].bbox_px
            if bbox is None:
                continue
            center = (bbox.y0 + bbox.y1) / 2.0
            if previous_center is not None and center <= previous_center:
                _fail(
                    "cell_row_order_mismatch",
                    "$.table.cells",
                    f"cell y-order contradicts declared row order in column {column.column_id!r}",
                )
            previous_center = center

    scale_x = inference.model_input_width_px / source.region.width_px
    scale_y = inference.model_input_height_px / source.region.height_px
    for cell in located:
        assert cell.bbox_px is not None
        effective_width = (cell.bbox_px.x1 - cell.bbox_px.x0) * scale_x
        effective_height = (cell.bbox_px.y1 - cell.bbox_px.y0) * scale_y
        if (
            effective_width < MIN_EFFECTIVE_CELL_WIDTH_PX
            or effective_height < MIN_EFFECTIVE_CELL_HEIGHT_PX
        ):
            _fail(
                "insufficient_effective_cell_resolution",
                "$.table.cells",
                f"cell {cell.coordinate!r} is only {effective_width:.1f}x"
                f"{effective_height:.1f} effective model-input pixels",
            )
