"""FastAPI image service backed by libbioimage.

Internal service: the Go control plane proxies its V2 image endpoints here and
owns auth, quota, and catalog. This service owns decode/convert only. It returns
PNG bytes for image operations and JSON for viewer info and histograms.

``create_app`` takes a runner (:class:`~ultra_deepagents.imaging.pool.ImagePool`
in production, :class:`~ultra_deepagents.imaging.pool.InlineRunner` in tests).
FastAPI/uvicorn are only required to run the service, so they are imported lazily
and live in the ``imaging`` optional-dependency extra.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import operator
import os
import shutil
import stat
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, cast

from ultra_deepagents.derivatives.files import FileIdentity, fsync_directory, same_open_file
from ultra_deepagents.imaging.constants import is_ultra_owned_pyramid
from ultra_deepagents.imaging.errors import ImageRequestError, SourceTooLargeError
from ultra_deepagents.imaging.selectors import (
    check_indices,
    check_thumbnail_size,
    check_tile_size,
    parse_channels,
    parse_fusion,
)

__all__ = ["create_app"]

logger = logging.getLogger("ultra_deepagents.imaging.service")

_PNG = "image/png"
_SCALAR_VOLUME_MAX_BYTES = 256 * 1024 * 1024
_SCALAR_DTYPE_BYTES = {"uint8": 1, "uint16": 2, "int16": 2, "float32": 4}
_SCALAR_VOLUME_RESIDENT_MULTIPLIER = 3
_DEFAULT_SCALAR_VOLUME_INFLIGHT_BYTES = 1024 * 1024 * 1024


def _scalar_volume_inflight_budget_bytes() -> int:
    raw = os.environ.get("ULTRA_IMGSVC_SCALAR_VOLUME_INFLIGHT_BYTES", "").strip()
    if not raw:
        return _DEFAULT_SCALAR_VOLUME_INFLIGHT_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_SCALAR_VOLUME_INFLIGHT_BYTES
    return parsed if parsed > 0 else _DEFAULT_SCALAR_VOLUME_INFLIGHT_BYTES


class _WeightedByteBudget:
    """Fail-fast process-local admission for large scalar response residency."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._used = 0
        self._lock = asyncio.Lock()

    async def try_acquire(self, weight: int) -> bool:
        async with self._lock:
            if self._used + weight > self.capacity:
                return False
            self._used += weight
            return True

    async def release(self, weight: int) -> None:
        async with self._lock:
            self._used = max(0, self._used - weight)


def _exact_integer(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"scalar-volume {field} must be an integer")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"scalar-volume {field} must be an integer") from exc


def _scalar_volume_envelope(vol: dict[str, Any]) -> tuple[Any, dict[str, str]]:
    width = _exact_integer(vol["width"], "width")
    height = _exact_integer(vol["height"], "height")
    depth = _exact_integer(vol["depth"], "depth")
    dtype = str(vol["dtype"]).strip().lower()
    bytes_per_voxel = _exact_integer(vol["bytes_per_voxel"], "bytes_per_voxel")
    if width <= 0 or height <= 0 or depth <= 0:
        raise ValueError("invalid scalar-volume geometry")
    if _SCALAR_DTYPE_BYTES.get(dtype) != bytes_per_voxel:
        raise ValueError("unsupported scalar-volume dtype/byte width")
    expected_length = width * height * depth * bytes_per_voxel
    if expected_length <= 0 or expected_length > _SCALAR_VOLUME_MAX_BYTES:
        raise ValueError("scalar-volume preview exceeds the bounded response policy")
    data = vol["data"]
    if len(data) != expected_length:
        raise ValueError("scalar-volume body length does not match geometry")

    raw_min = float(vol["raw_min"])
    raw_max = float(vol["raw_max"])
    slope = float(vol["scl_slope"])
    intercept = float(vol["scl_inter"])
    values = (
        raw_min,
        raw_max,
        slope,
        intercept,
        raw_min * slope + intercept,
        raw_max * slope + intercept,
    )
    if not all(math.isfinite(value) for value in values) or slope == 0 or raw_max < raw_min:
        raise ValueError("scalar-volume intensity metadata is invalid")

    channel = _exact_integer(vol["channel"], "channel")
    time_index = _exact_integer(vol["t"], "time")
    source_width = _exact_integer(vol["source_width"], "source_width")
    source_height = _exact_integer(vol["source_height"], "source_height")
    source_depth = _exact_integer(vol["source_depth"], "source_depth")
    downsample_x = _exact_integer(vol["downsample_x"], "downsample_x")
    downsample_y = _exact_integer(vol["downsample_y"], "downsample_y")
    downsample_z = _exact_integer(vol["downsample_z"], "downsample_z")
    preview_policy = str(vol["preview_policy"]).strip()
    sampling = str(vol.get("sampling", "box")).strip().lower()
    if channel < 0 or time_index < 0:
        raise ValueError("scalar-volume channel/time identity must be nonnegative")
    if (
        min(source_width, source_height, source_depth, downsample_x, downsample_y, downsample_z)
        <= 0
    ):
        raise ValueError("scalar-volume source geometry/provenance must be positive")
    delivered = (
        (source_width + downsample_x - 1) // downsample_x,
        (source_height + downsample_y - 1) // downsample_y,
        (source_depth + downsample_z - 1) // downsample_z,
    )
    if (
        delivered != (width, height, depth)
        or not preview_policy
        or sampling not in {"box", "nearest"}
    ):
        raise ValueError("scalar-volume provenance does not match the delivery grid")

    headers = {
        "x-volume-width": str(width),
        "x-volume-height": str(height),
        "x-volume-depth": str(depth),
        "x-volume-dtype": dtype,
        "x-volume-bytes-per-voxel": str(bytes_per_voxel),
        "x-volume-raw-min": str(raw_min),
        "x-volume-raw-max": str(raw_max),
        "x-volume-scl-slope": str(slope),
        "x-volume-scl-inter": str(intercept),
        "x-volume-channel": str(channel),
        "x-volume-time": str(time_index),
        "x-volume-source-width": str(source_width),
        "x-volume-source-height": str(source_height),
        "x-volume-source-depth": str(source_depth),
        "x-volume-downsample-x": str(downsample_x),
        "x-volume-downsample-y": str(downsample_y),
        "x-volume-downsample-z": str(downsample_z),
        "x-volume-preview-policy": preview_policy,
        "x-volume-sampling": sampling,
    }
    return data, headers


# --- Local pyramid cache ----------------------------------------------------
# A derived OME-BigTIFF pyramid has many scattered IFDs (z x channel x level);
# libbioimage scans them with thousands of tiny random reads. That is instant on
# local disk but HANGS over the cross-building barrel NFS (a single z-slice read
# measured >180s and tripped the op timeout, surfacing to users as "Failed to
# load image"). A pyramid is a regenerable cache, not durable data, so serve it
# from local disk: copy-on-first-use (one sequential NFS read, fast) into a
# size-bounded LRU, after which every tile/slice/atlas read is local. Best-effort:
# any error degrades to the original (NFS) path so serving never hard-fails.
_PYRAMID_CACHE_ENABLED = os.environ.get(
    "ULTRA_IMGSVC_LOCAL_PYRAMID_CACHE", "1"
).strip().lower() not in ("0", "false", "no")
_PYRAMID_CACHE_DIR = os.environ.get(
    "ULTRA_IMGSVC_LOCAL_PYRAMID_CACHE_DIR", ""
).strip() or os.path.join(tempfile.gettempdir(), "ultra-pyramid-cache")
# One copy per pyramid, however many requests wait for it, and only a few at once: they all
# share one network link.
_PYRAMID_COPIES_AT_ONCE = 4
_pyramid_copiers = ThreadPoolExecutor(_PYRAMID_COPIES_AT_ONCE, thread_name_prefix="pyramid-copy")
_pyramid_copies: dict[str, Future[str]] = {}
_pyramid_copies_lock = threading.Lock()
# Bytes that the running copies will add to the cache.
_pyramid_bytes_arriving = 0
_pyramid_space = threading.Condition()


def _pyramid_cache_budget_bytes() -> int:
    raw = os.environ.get("ULTRA_IMGSVC_LOCAL_PYRAMID_CACHE_BYTES", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return 64 * 1024 * 1024 * 1024  # 64 GiB


def _pyramid_access_marker(path: str) -> str:
    return f"{path}.access"


def _pyramid_cache_slot(path: str) -> tuple[str, FileIdentity] | None:
    """Where the local copy of this generation of a pyramid belongs, and which one it is.

    None for a file that is read where it is: no derived pyramid, not readable, or larger than
    the whole cache.
    """
    if not _PYRAMID_CACHE_ENABLED or not is_ultra_owned_pyramid(path):
        return None
    try:
        info = os.lstat(path)
    except OSError:
        return None
    identity = FileIdentity.of(info)
    if (
        not stat.S_ISREG(info.st_mode)
        or not 0 < identity.size_bytes <= _pyramid_cache_budget_bytes()
    ):
        return None
    key = hashlib.sha256(f"{path}|{identity}".encode()).hexdigest()
    return os.path.join(_PYRAMID_CACHE_DIR, "derived", f"{key}__pyramid.tif"), identity


def _cached_pyramid_ready(path: str, expected_size: int) -> bool:
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size == expected_size


@contextmanager
def _pyramid_cache_space(size: int) -> Iterator[None]:
    """Room for one more copy, which waits if the cache cannot hold all that are running."""
    global _pyramid_bytes_arriving
    budget = _pyramid_cache_budget_bytes()
    with _pyramid_space:
        _pyramid_space.wait_for(
            lambda: not _pyramid_bytes_arriving or _pyramid_bytes_arriving + size <= budget
        )
        _pyramid_bytes_arriving += size
        _evict_pyramid_cache(_pyramid_bytes_arriving)
    try:
        yield
    finally:
        with _pyramid_space:
            _pyramid_bytes_arriving -= size
            _pyramid_space.notify_all()


def _copy_stable_pyramid(
    source_path: str,
    local_path: str,
    expected_identity: FileIdentity,
) -> None:
    """Publish a complete copy, or none if the source changed meanwhile."""
    source_descriptor = os.open(source_path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    temp_path: str | None = None
    try:
        if FileIdentity.of(os.fstat(source_descriptor)) != expected_identity:
            return
        temp_descriptor, temp_path = tempfile.mkstemp(
            prefix=f".{os.path.basename(local_path)}.tmp-",
            dir=os.path.dirname(local_path),
        )
        with (
            os.fdopen(source_descriptor, "rb", closefd=False) as source_stream,
            os.fdopen(temp_descriptor, "wb") as destination_stream,
        ):
            shutil.copyfileobj(source_stream, destination_stream, length=1024 * 1024)
            destination_stream.flush()
            os.fchmod(destination_stream.fileno(), 0o600)
            os.fsync(destination_stream.fileno())
        if (
            FileIdentity.of(os.fstat(source_descriptor)) != expected_identity
            or not same_open_file(source_descriptor, Path(source_path))
            or os.stat(temp_path).st_size != expected_identity.size_bytes
        ):
            return
        os.replace(temp_path, local_path)
        temp_path = None
        fsync_directory(Path(local_path).parent)
    finally:
        os.close(source_descriptor)
        if temp_path is not None:
            with suppress(OSError):
                os.remove(temp_path)


def _touch_pyramid_access_marker(path: str) -> None:
    """Record cache recency without mutating the scientific source file's stat identity."""
    marker = _pyramid_access_marker(path)
    descriptor = os.open(marker, os.O_CREAT | os.O_WRONLY, 0o600)
    os.close(descriptor)
    os.utime(marker, None)


def _evict_pyramid_cache(incoming: int) -> None:
    """LRU-evict cached pyramids by access time to keep the cache under budget."""
    try:
        budget = _pyramid_cache_budget_bytes()
        entries: list[tuple[float, int, str]] = []
        total = 0
        cache_directories = (
            _PYRAMID_CACHE_DIR,
            os.path.join(_PYRAMID_CACHE_DIR, "derived"),
        )
        for directory in cache_directories:
            try:
                names = os.listdir(directory)
            except OSError:
                continue
            for name in names:
                if not name.endswith(".tif"):
                    continue
                fp = os.path.join(directory, name)
                try:
                    s = os.stat(fp)
                except OSError:
                    continue
                try:
                    recency = os.stat(_pyramid_access_marker(fp)).st_mtime
                except OSError:
                    recency = s.st_atime
                entries.append((recency, s.st_size, fp))
                total += s.st_size
        entries.sort()  # least-recently-accessed first
        while total + incoming > budget and entries:
            _, sz, fp = entries.pop(0)
            try:
                os.remove(fp)
                total -= sz
            except OSError:
                pass
            with suppress(OSError):
                os.remove(_pyramid_access_marker(fp))
    except OSError:
        pass


def _localized_pyramid(path: str) -> str | None:
    """What to read instead of ``path``, or None if a copy has to be made first."""
    slot = _pyramid_cache_slot(path)
    if slot is None:
        return path
    local, source = slot
    if not _cached_pyramid_ready(local, source.size_bytes):
        return None
    with suppress(OSError):
        # Keep LRU recency in a companion marker. Even an atime-only utime changes
        # ctime on the TIFF itself, which invalidates exact Mask plans while
        # another request is decoding the same warm localized source.
        _touch_pyramid_access_marker(local)
    return local


def _copy_pyramid(path: str) -> str:
    slot = _pyramid_cache_slot(path)
    if slot is not None:
        local, source = slot
        try:
            if not _cached_pyramid_ready(local, source.size_bytes):
                os.makedirs(os.path.dirname(local), exist_ok=True)
                with _pyramid_cache_space(source.size_bytes):
                    _copy_stable_pyramid(path, local, source)
        except OSError as exc:
            logger.warning("no local copy of pyramid %s: %s", path, exc)
    return _localized_pyramid(path) or path


def _pyramid_copy(path: str) -> Future[str]:
    """The copy of this pyramid that is running or waiting its turn, or a new one."""
    with _pyramid_copies_lock:
        copy = _pyramid_copies.get(path)
        if copy is None:
            copy = _pyramid_copies[path] = _pyramid_copiers.submit(_copy_pyramid, path)
            copy.add_done_callback(lambda _: _pyramid_copies.pop(path))
        return copy


def localize_pyramid(path: str) -> str:
    """The local copy of a derived pyramid (see the note above); the original path for
    anything else, and after any error, so that serving never fails here."""
    return _localized_pyramid(path) or _pyramid_copy(path).result()


async def _localize_pyramid_async(path: str) -> str:
    """``localize_pyramid`` for a request. A cold multi-GB pyramid takes about a minute over
    NFS; the requests that wait for it hold neither the event loop nor one of the threads
    that all requests share."""
    from starlette.concurrency import run_in_threadpool  # lazy: service-only dep

    localized = await run_in_threadpool(_localized_pyramid, path)
    if localized is not None:
        return localized
    return await asyncio.shield(asyncio.wrap_future(_pyramid_copy(path)))


async def _check_channels(runner: Any, path: str, channels: list[int] | None) -> None:
    if channels is None:
        return
    meta = await runner.call("meta", path)
    count = int(meta.get("image_num_c", 1) or 1)
    if max(channels) > count:
        raise ImageRequestError(f"channel selection is out of range for source C={count}")


def _histogram_channels(channel: int | None, channels: str | None, scope: str) -> list[int]:
    if channel is not None and channels is not None:
        raise ImageRequestError("histogram channel selectors are ambiguous")
    check_indices(channel=channel)
    selected = parse_channels(channels) or [channel or 0]
    if scope == "volume" and len(selected) != 1:
        raise ImageRequestError("volume histogram requires exactly one channel")
    return [index + 1 for index in selected]


def create_app(runner: Any = None, *, prefer_real: bool = True):
    try:
        from fastapi import HTTPException, Response

        from ultra_deepagents.imaging.web import image_app
    except Exception as exc:  # pragma: no cover - exercised only without fastapi
        raise RuntimeError(
            "image service requires fastapi/uvicorn (install the 'imaging' extra)"
        ) from exc

    if runner is None:
        from ultra_deepagents.imaging.pool import ImagePool

        runner = ImagePool(prefer_real=prefer_real)

    app = image_app("Ultra Image Service")
    app.state.runner = runner
    scalar_volume_budget = _WeightedByteBudget(_scalar_volume_inflight_budget_bytes())
    app.state.scalar_volume_budget = scalar_volume_budget

    class _ScalarBudgetResponse(Response):
        def __init__(self, *, budget: _WeightedByteBudget, weight: int, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._budget = budget
            self._weight = weight

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            try:
                await super().__call__(scope, receive, send)
            finally:
                await self._budget.release(self._weight)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "workers": runner.workers}

    @app.get("/tile")
    async def tile(
        path: str,
        level: int = 0,
        col: int = 0,
        row: int = 0,
        size: int = 512,
        t: int = 0,
        z: int = 0,
        channels: str | None = None,
        channel_colors: str | None = None,
    ):
        check_indices(level=level, col=col, row=row, t=t, z=z)
        check_tile_size(size)
        remap, fuse_colors = parse_fusion(channels, channel_colors)
        path = await _localize_pyramid_async(path)
        await _check_channels(runner, path, remap)
        png = await runner.call(
            "tile",
            path,
            level=level,
            col=col,
            row=row,
            tile_size=size,
            t=t,
            z=z,
            channels=remap,
            colors=fuse_colors,
        )
        return Response(content=png, media_type=_PNG)

    @app.get("/slice")
    async def slice_plane(
        path: str,
        z: int | None = None,
        t: int | None = None,
        level: int | None = None,
        channels: str | None = None,
        channel_colors: str | None = None,
        full_resolution: bool = True,
        scalar_render_mode: str = "intensity",
        scalar_threshold_value: float | None = None,
        scalar_threshold_foreground: str = "above",
    ):
        check_indices(z=z, t=t, level=level)
        remap, fuse_colors = parse_fusion(channels, channel_colors)
        path = await _localize_pyramid_async(path)
        await _check_channels(runner, path, remap)
        # full_resolution=False (transient z-scrub frame) lets the engine pick a
        # bounded pyramid level; the settled view (True) reads the native plane so
        # pixel measurements stay exact. An explicit level always wins.
        png = await runner.call(
            "slice_plane",
            path,
            z=z,
            t=t,
            level=level,
            channels=remap,
            colors=fuse_colors,
            full_resolution=full_resolution,
            scalar_render_mode=scalar_render_mode,
            scalar_threshold_value=scalar_threshold_value,
            scalar_threshold_foreground=scalar_threshold_foreground,
        )
        return Response(content=png, media_type=_PNG)

    @app.get("/thumbnail")
    async def thumbnail(
        path: str,
        max_size: int = 256,
        z: int | None = None,
        level: int | None = None,
        channels: str | None = None,
        channel_colors: str | None = None,
    ):
        check_indices(z=z, level=level)
        check_thumbnail_size(max_size)
        remap, fuse_colors = parse_fusion(channels, channel_colors)
        path = await _localize_pyramid_async(path)
        await _check_channels(runner, path, remap)
        png = await runner.call(
            "thumbnail",
            path,
            max_size=max_size,
            z=z,
            level=level,
            channels=remap,
            colors=fuse_colors,
        )
        return Response(content=png, media_type=_PNG)

    @app.get("/atlas")
    async def atlas(
        path: str,
        level: int | None = None,
        t: int = 0,
        channels: str | None = None,
        channel_colors: str | None = None,
    ):
        check_indices(level=level, t=t)
        remap, fuse_colors = parse_fusion(channels, channel_colors)
        path = await _localize_pyramid_async(path)
        await _check_channels(runner, path, remap)
        if getattr(runner, "workers", 1) > 1:
            # Multiple worker processes: fan the per-plane reads out across the pool
            # (the binding's global lock serializes them within one worker, so this is
            # the only way to parallelize a deep stack). Byte-identical to engine.atlas().
            from ultra_deepagents.imaging.atlas import assemble_atlas

            png = await assemble_atlas(
                runner, path, channels=remap, colors=fuse_colors, level=level, t=t
            )
        else:
            # Single process (InlineRunner / externally-managed): the sequential path.
            png = await runner.call(
                "atlas",
                path,
                level=level,
                channels=remap,
                colors=fuse_colors,
                t=t,
            )
        return Response(content=png, media_type=_PNG)

    @app.get("/histogram")
    async def histogram(
        path: str,
        bins: int = 256,
        channel: int | None = None,
        channels: str | None = None,
        t: int = 0,
        scope: str = "display",
    ) -> dict[str, Any]:
        normalized_scope = str(scope).strip().lower()
        if normalized_scope not in {"display", "volume"}:
            raise ImageRequestError("unsupported histogram scope")
        selected = _histogram_channels(channel, channels, normalized_scope)
        return cast(
            dict[str, Any],
            await runner.call(
                "histogram",
                await _localize_pyramid_async(path),
                bins=bins,
                channels=selected,
                t=t,
                scope=normalized_scope,
            ),
        )

    @app.get("/viewerinfo")
    async def viewerinfo(path: str, name: str | None = None) -> dict[str, Any]:
        # ``name`` (the upload's original filename) lets HDF5-data files be detected
        # when the on-disk blob path has lost its extension; harmless for images.
        return cast(
            dict[str, Any],
            await runner.call(
                "viewer_info",
                await _localize_pyramid_async(path),
                name=name,
            ),
        )

    @app.get("/video-poster")
    async def video_poster(path: str, t: float = 1.0, max_size: int = 512):
        # ffmpeg runs as a bounded subprocess, off the libbioimage decode pool.
        from ultra_deepagents.imaging import video

        png = await video.extract_poster(path, time_seconds=t, max_size=max_size)
        return Response(
            content=png, media_type=_PNG, headers={"Cache-Control": "private, max-age=3600"}
        )

    @app.get("/scalar-volume")
    async def scalar_volume(path: str, channel: int = 0, t: int = 0, sampling: str = "box"):
        path = await _localize_pyramid_async(path)
        from ultra_deepagents.imaging.atlas import (
            SCALAR_MASK_NATIVE_POLICY,
            validate_scalar_plan,
        )

        plan = await runner.call("scalar_plan", path, channel=channel, t=t, sampling=sampling)
        output_bytes = validate_scalar_plan(plan)
        resident_bytes = output_bytes * _SCALAR_VOLUME_RESIDENT_MULTIPLIER
        if resident_bytes > scalar_volume_budget.capacity:
            raise SourceTooLargeError(
                f"scalar volume needs {resident_bytes} bytes of memory; the service may use "
                f"{scalar_volume_budget.capacity} for all volumes"
            )
        if not await scalar_volume_budget.try_acquire(resident_bytes):
            raise HTTPException(
                status_code=503,
                detail="scalar-volume process residency budget is currently exhausted",
                headers={"Retry-After": "1"},
            )
        try:
            if (
                getattr(runner, "workers", 1) > 1
                or plan.get("preview_policy") == SCALAR_MASK_NATIVE_POLICY
            ):
                from ultra_deepagents.imaging.atlas import assemble_scalar_volume

                vol = await assemble_scalar_volume(
                    runner,
                    path,
                    channel=channel,
                    t=t,
                    sampling=sampling,
                    plan=plan,
                )
            else:
                vol = await runner.call(
                    "scalar_volume", path, channel=channel, t=t, sampling=sampling
                )
            data, headers = _scalar_volume_envelope(vol)
            return _ScalarBudgetResponse(
                budget=scalar_volume_budget,
                weight=resident_bytes,
                content=data,
                media_type="application/octet-stream",
                headers=headers,
            )
        except BaseException:
            await scalar_volume_budget.release(resident_bytes)
            raise

    # --- HDF5 data viewer -------------------------------------------------------
    # These serve the frontend HDF5 explorer (frontend/src/components/viewer/hdf5).
    # The Go control plane resolves file_id -> path + forwards dataset_path (+ the
    # per-endpoint params). Response shapes are the frozen FE wire contract
    # (frontend/src/types.ts Hdf5* types). Heavy reads run in the pool (runner.call), bounded +
    # downsampled inside imaging/hdf5.py.
    @app.get("/hdf5/dataset")
    async def hdf5_dataset(path: str, dataset_path: str, file_id: str = ""):
        return await runner.call("hdf5_dataset_summary", path, dataset_path, file_id=file_id)

    @app.get("/hdf5/materials/dashboard")
    async def hdf5_materials_dashboard(path: str, file_id: str = ""):
        return await runner.call("hdf5_materials_dashboard", path, file_id=file_id)

    @app.get("/hdf5/preview/slice")
    async def hdf5_slice(
        path: str,
        dataset_path: str,
        axis: str = "z",
        index: int | None = None,
        component: int = 0,
        feature_ids: str | None = None,
    ):
        png = await runner.call(
            "hdf5_slice_png",
            path,
            dataset_path,
            axis=axis,
            index=index,
            component=component,
            feature_ids=feature_ids,
        )
        return Response(
            content=png, media_type=_PNG, headers={"Cache-Control": "private, max-age=3600"}
        )

    @app.get("/hdf5/preview/atlas")
    async def hdf5_atlas(
        path: str,
        dataset_path: str,
        enhancement: str | None = None,
        fusion_method: str | None = None,
        negative: str | None = None,
        channels: str | None = None,
        component: int = 0,
        feature_ids: str | None = None,
    ):
        png = await runner.call(
            "hdf5_atlas_png",
            path,
            dataset_path,
            component=component,
            feature_ids=feature_ids,
        )
        return Response(
            content=png, media_type=_PNG, headers={"Cache-Control": "private, max-age=3600"}
        )

    @app.get("/hdf5/preview/scalar-volume")
    async def hdf5_scalar_volume(path: str, dataset_path: str, channel: int = 0):
        vol = await runner.call("hdf5_scalar_volume", path, dataset_path, channel=channel)
        data, headers = _scalar_volume_envelope(vol)
        return Response(content=data, media_type="application/octet-stream", headers=headers)

    @app.get("/hdf5/preview/histogram")
    async def hdf5_histogram(
        path: str, dataset_path: str, component: int = 0, bins: int = 24, file_id: str = ""
    ):
        return await runner.call(
            "hdf5_histogram",
            path,
            dataset_path,
            component=component,
            bins=bins,
            file_id=file_id,
        )

    @app.get("/hdf5/preview/table")
    async def hdf5_table(
        path: str, dataset_path: str, offset: int = 0, limit: int = 12, file_id: str = ""
    ):
        return await runner.call(
            "hdf5_table",
            path,
            dataset_path,
            offset=offset,
            limit=limit,
            file_id=file_id,
        )

    return app
