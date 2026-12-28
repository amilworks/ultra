"""Open a file, and find objects in it without following a link to another file."""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable
from typing import Any, TypeGuard, TypeVar

from ultra_deepagents.imaging.errors import DatasetNotFoundError, decoding
from ultra_deepagents.imaging.hdf5.limits import MAX_GROUP_CHILDREN, MAX_TREE_DEPTH, MAX_TREE_NODES


def _open(path: str):
    with decoding(path):
        import h5py  # without it, HDF5 is one more format that nothing here can read

        # locking=False: files sit on NFS, where HDF5's default file lock can
        # hang the open indefinitely (uninterruptible D-state). Opens are always
        # read-only here, so the lock (which coordinates writers) is unnecessary.
        return h5py.File(path, "r", locking=False)


def _safe_close(h5: Any) -> None:
    try:
        h5.close()
    except Exception:  # noqa: BLE001
        pass


Answer = TypeVar("Answer")
_ANSWERS: dict[tuple[Any, ...], Any] = {}


def _remembered(path: str, key: tuple[Any, ...], answer: Callable[[], Answer]) -> Answer:
    """``answer()``, kept by this worker until the file at ``path`` changes."""
    try:
        version = os.stat(path).st_mtime_ns
    except OSError:
        version = 0
    key = (path, version, *key)
    if key not in _ANSWERS:
        new = answer()
        if len(_ANSWERS) >= 512:
            del _ANSWERS[next(iter(_ANSWERS))]  # the oldest
        _ANSWERS[key] = new
    kept: Answer = _ANSWERS[key]
    return kept


def _is_dataset(obj: Any) -> TypeGuard[Any]:
    import h5py

    return isinstance(obj, h5py.Dataset)


def _is_group(obj: Any) -> TypeGuard[Any]:
    import h5py

    return isinstance(obj, h5py.Group)


_MAX_LINK_RESOLUTION_DEPTH = 16


def _hard_child(group: Any, key: str, *, _depth: int = 0) -> Any | None:
    """Resolve one direct child, following only links that stay INSIDE this file.

    Hard links resolve directly. Internal soft links are followed — they are used
    pervasively by legitimate scientific HDF5 (e.g. NeXus ``/entry/data`` -> detector
    data) — but the soft link's target is re-resolved through this SAME gate, so a
    soft link that chains to an external link is rejected at the external hop and the
    referenced outside file is never opened. External links (which reference OTHER
    files by path — a traversal risk on untrusted uploads), soft-link chains deeper
    than a bounded limit, and unknown link types are always rejected.
    """
    import h5py

    if not _is_group(group) or _depth > _MAX_LINK_RESOLUTION_DEPTH:
        return None
    try:
        link = group.get(str(key), getlink=True)
        if isinstance(link, h5py.HardLink):
            return group.get(str(key))
        if isinstance(link, h5py.SoftLink):
            target = str(getattr(link, "path", "") or "")
            if not target:
                return None
            root = group.file if target.startswith("/") else group
            return _hard_object_at_path(root, target, _depth=_depth + 1)
        # ExternalLink or an unknown link type: never dereferenced.
        return None
    except Exception:  # noqa: BLE001
        return None


def _direct_hard_child(group: Any, key: str) -> Any | None:
    """Return a direct hard-linked child without following soft/external links."""
    import h5py

    if not _is_group(group):
        return None
    try:
        link = group.get(str(key), getlink=True)
        return group.get(str(key)) if isinstance(link, h5py.HardLink) else None
    except Exception:  # noqa: BLE001
        return None


def _direct_hard_object_at_path(h5: Any, path: str) -> Any | None:
    """Resolve every component of an absolute path through direct hard links only."""
    text = str(path or "")
    if not text.startswith("/") or "\x00" in text:
        return None
    current = h5
    for part in (segment for segment in text.split("/") if segment):
        current = _direct_hard_child(current, part)
        if current is None:
            return None
    return current


def _hard_object_at_path(h5: Any, path: str, *, _depth: int = 0) -> Any | None:
    """Resolve ``path`` component-by-component, following only in-file links.

    ``_depth`` tracks soft-link resolution hops (not path length) so a soft-link
    chain cannot recurse without bound.
    """
    text = str(path or "")
    if "\x00" in text:
        return None
    parts = text.split("/")
    if text.startswith("/"):
        parts = parts[1:]
    if parts and parts[-1] == "":
        parts = parts[:-1]
    if not parts or any(part in {"", ".", ".."} for part in parts):
        return h5 if text in {"/", ""} else None
    current = h5
    for index, part in enumerate(parts):
        current = _hard_child(current, part, _depth=_depth)
        if current is None:
            return None
        if index < len(parts) - 1 and not _is_group(current):
            return None
    return current


def _resolve_dataset(h5: Any, dataset_path: str):
    if not dataset_path or not str(dataset_path).strip():
        raise DatasetNotFoundError("dataset not found: empty dataset_path")
    obj = _hard_object_at_path(h5, str(dataset_path).strip())
    if obj is None:
        raise DatasetNotFoundError(f"dataset not found: {dataset_path}")
    if not _is_dataset(obj):
        raise DatasetNotFoundError(f"path is a group, not a dataset: {dataset_path}")
    return obj


def _bounded_child_names(group: Any, limit: int = MAX_GROUP_CHILDREN):
    """Iterate child names lazily; obtaining a name does not dereference its link."""
    try:
        yield from itertools.islice(group.keys(), max(0, int(limit)))
    except Exception:  # noqa: BLE001
        return


def _object_address(obj: Any) -> int | None:
    try:
        import h5py

        return int(h5py.h5o.get_info(obj.id).addr)
    except Exception:  # noqa: BLE001
        return None


def _hard_links_scoped_to_parent(obj: Any, parent: Any) -> bool:
    """Fail closed when a hard-linked object has owners outside this parent."""
    try:
        import h5py

        address = _object_address(obj)
        reference_count = int(h5py.h5o.get_info(obj.id).rc)
        if address is None or reference_count <= 0:
            return False
        local_count = sum(
            1
            for key in _bounded_child_names(parent)
            if _object_address(_direct_hard_child(parent, key)) == address
        )
        return local_count == reference_count
    except Exception:  # noqa: BLE001
        return False


def _visit_hard_objects(h5: Any, callback: Any) -> None:
    """Bounded depth-first visitor over hard-linked groups/datasets only."""
    seen: set[int] = set()
    root_address = _object_address(h5)
    if root_address is not None:
        seen.add(root_address)
    state = {"nodes": 0, "stop": False}

    def _walk(group: Any, prefix: str, depth: int) -> None:
        if state["stop"] or depth > MAX_TREE_DEPTH:
            return
        for key in _bounded_child_names(group):
            if state["nodes"] >= MAX_TREE_NODES:
                state["stop"] = True
                return
            child = _hard_child(group, key)
            if child is None:
                continue
            address = _object_address(child)
            if address is not None and address in seen:
                continue
            if address is not None:
                seen.add(address)
            state["nodes"] += 1
            name = f"{prefix}/{key}" if prefix else str(key)
            if callback(name, child) is True:
                state["stop"] = True
                return
            if _is_group(child):
                _walk(child, name, depth + 1)
                if state["stop"]:
                    return

    _walk(h5, "", 1)
