"""Where the reviewed survey frames come from and what their EXIF block says."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import logging
import os
import shutil
import ssl
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from PIL import Image

from ultra_deepagents.rarespot.geospatial import read_exif_gps
from ultra_deepagents.training.adapters import MaterializeContext
from ultra_deepagents.training.gt2_census import select_gt_layer
from ultra_deepagents.training.manifests import RARESPOT_MANIFEST

logger = logging.getLogger(__name__)

_EXIF_MAKE = 271
_EXIF_MODEL = 272
_EXIF_DATETIME = 306
_EXIF_IFD = 0x8769
_EXIF_DATETIME_ORIGINAL = 36867
_EXIF_FOCAL_LENGTH = 37386


class FrameSource(Protocol):
    """The source seam for materialization: list frames, fetch one."""

    def list_frames(self) -> list[str]: ...

    def fetch(self, frame: str) -> tuple[Path, Path]:
        """Return ``(image_path, gobject_xml_path)`` for a frame stem."""
        ...


class LocalDirectoryFrameSource:
    """Directory of ``<stem>.JPG`` + ``<stem>.JPG.xml`` pairs (e.g. test-prairie/)."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)

    def list_frames(self) -> list[str]:
        stems: list[str] = []
        for xml_path in sorted(self._root.glob("*.xml")):
            name = xml_path.name
            if not name.lower().endswith(".jpg.xml"):
                continue
            stems.append(name[: -len(".JPG.xml")])
        return stems

    def fetch(self, frame: str) -> tuple[Path, Path]:
        for suffix in (".JPG", ".jpg", ".JPEG", ".jpeg"):
            image_path = self._root / f"{frame}{suffix}"
            if image_path.is_file():
                xml_path = self._root / f"{image_path.name}.xml"
                if xml_path.is_file():
                    return image_path, xml_path
        raise FileNotFoundError(
            f"frame {frame!r} (image + GObject XML) not found under {self._root}"
        )


class BisqueFrameSource:
    """Pull reviewed frames + GT XML from the BisQue ``Prairie_Dog_Active_Learning``
    pool into a cache dir shaped exactly like ``LocalDirectoryFrameSource`` input
    (``<stem>.JPG`` + ``<stem>.JPG.xml`` with ``<image>`` as the XML root).

    Wire shapes mirror the Go BisqueService (httpapi/bisque.go):
    ``/data_service/dataset/?query=&wpublic=&limit=&offset=`` (paginated to
    exhaustion) finds the pool, ``?view=deep`` on a resource URI resolves dataset
    members and an image's stacked GObject layers, ``/blob_service/{uniq}``
    serves the original frame bytes; every request carries HTTP Basic auth. A
    frame is "reviewed" when its deep XML has a layer matching the manifest
    ``gt_layer_priority`` (gt2 first). An explicit ``tag_query`` swaps the
    dataset walk for a paginated ``/data_service/image/`` search.
    """

    DEFAULT_DATASET = "Prairie_Dog_Active_Learning"
    PAGE_LIMIT = 100

    def __init__(
        self,
        *,
        root_url: str | None = None,
        username: str | None = None,
        password: str | None = None,
        dataset: str | None = None,
        tag_query: str | None = None,
        cache_dir: str | Path | None = None,
        timeout: float = 60.0,
    ) -> None:
        # Fail fast at CONSTRUCTION: resolve_frame_source routes kind=='bisque'
        # here, and a mid-sync auth surprise is worse than a refused dispatch.
        self._root_url = _config_value(
            root_url, "ULTRA_TRAINING_BISQUE_ROOT_URL", "ULTRA_CONTROL_BISQUE_ROOT_URL"
        ).rstrip("/")
        username = _config_value(
            username, "ULTRA_TRAINING_BISQUE_USERNAME", "ULTRA_CONTROL_BISQUE_USERNAME"
        )
        password = _config_value(
            password, "ULTRA_TRAINING_BISQUE_PASSWORD", "ULTRA_CONTROL_BISQUE_PASSWORD"
        )
        if not self._root_url:
            raise ValueError(
                "BisQue frame source needs a root URL: pass root_url= or set "
                "ULTRA_TRAINING_BISQUE_ROOT_URL (or ULTRA_CONTROL_BISQUE_ROOT_URL)"
            )
        if not username or not password:
            raise ValueError(
                "BisQue frame source needs credentials: pass username=/password= or set "
                "ULTRA_TRAINING_BISQUE_USERNAME/PASSWORD (or ULTRA_CONTROL_BISQUE_USERNAME/PASSWORD)"
            )
        self._dataset = (
            _config_value(dataset, "ULTRA_TRAINING_BISQUE_DATASET") or self.DEFAULT_DATASET
        )
        self._tag_query = _config_value(tag_query, "ULTRA_TRAINING_BISQUE_TAG_QUERY")
        cache = _config_value(cache_dir, "ULTRA_TRAINING_BISQUE_CACHE_DIR")
        self._cache_dir = (
            Path(cache) if cache else Path(tempfile.mkdtemp(prefix="goldgate-bisque-"))
        )
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        token = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
        self._headers = {"Accept": "text/xml", "Authorization": f"Basic {token}"}
        self._timeout = max(1.0, float(timeout))
        self._frames: dict[str, dict[str, Any]] | None = None

    def list_frames(self) -> list[str]:
        frames = self._frame_index()
        return sorted(stem for stem, entry in frames.items() if entry["reviewed"])

    def fetch(self, frame: str) -> tuple[Path, Path]:
        entry = self._frame_index().get(frame)
        if entry is None:
            raise FileNotFoundError(
                f"frame {frame!r} not found in BisQue pool {self._pool_label()}"
            )
        uniq = str(entry["resource_uniq"] or "")
        if not uniq:
            raise RuntimeError(f"BisQue frame {frame!r} has no resource_uniq for blob download")
        image_path = self._cache_dir / f"{frame}.JPG"
        # A re-upload of identical pixels mints a NEW resource_uniq (plan 5c),
        # so the uniq marker is what makes stem-named cache reuse safe.
        marker = self._cache_dir / f"{frame}.JPG.uniq"
        cached = (
            image_path.is_file()
            and image_path.stat().st_size > 0
            and marker.is_file()
            and marker.read_text(encoding="utf-8").strip() == uniq
        )
        if not cached:
            blob_url = f"{self._root_url}/blob_service/{urllib_parse.quote(uniq, safe='')}"
            self._download(blob_url, image_path)
            marker.write_text(uniq, encoding="utf-8")
        return image_path, entry["xml_path"]

    # ------------------------------------------------------------- pool walk

    def _frame_index(self) -> dict[str, dict[str, Any]]:
        if self._frames is not None:
            return self._frames
        frames: dict[str, dict[str, Any]] = {}
        unreviewed = 0
        for member_uri in self._member_uris():
            element = self._fetch_deep(member_uri)
            image = element if element.tag == "image" else element.find(".//image")
            if image is None:
                logger.warning("BisQue pool member %s is not an image; skipped", member_uri)
                continue
            stem = frame_stem(str(image.get("name") or "").strip())
            if not stem:
                logger.warning("BisQue pool member %s has no name; skipped", member_uri)
                continue
            if stem in frames:
                raise ValueError(
                    f"duplicate frame stem {stem!r} in BisQue pool {self._pool_label()}"
                )
            try:
                select_gt_layer(image)
                reviewed = True
            except ValueError as exc:
                reviewed = False
                unreviewed += 1
                logger.info("BisQue frame %s excluded from the reviewed pool: %s", stem, exc)
            # Written as <stem>.JPG.xml with <image> as root so downstream
            # (extract_frame_exif, select_gt_layer, tiling) works IDENTICALLY
            # to the local-directory path.
            xml_path = self._cache_dir / f"{stem}.JPG.xml"
            xml_path.write_bytes(ET.tostring(image, encoding="utf-8"))
            frames[stem] = {
                "uri": member_uri,
                "resource_uniq": str(image.get("resource_uniq") or "").strip(),
                "xml_path": xml_path,
                "reviewed": reviewed,
            }
        logger.info(
            "BisQue pool %s: %d frames, %d reviewed, %d without a GT layer in %s",
            self._pool_label(),
            len(frames),
            len(frames) - unreviewed,
            unreviewed,
            list(RARESPOT_MANIFEST.gt_layer_priority),
        )
        self._frames = frames
        return frames

    def _member_uris(self) -> list[str]:
        if self._tag_query:
            uris: list[str] = []
            for element in self._paged_resources("image", [("tag_query", self._tag_query)]):
                uri = str(element.get("uri") or "").strip()
                if not uri:
                    continue
                resolved = urllib_parse.urljoin(self._root_url + "/", uri)
                if resolved not in uris:
                    uris.append(resolved)
            return uris
        dataset_element = self._fetch_deep(self._dataset_uri())
        dataset = (
            dataset_element
            if dataset_element.tag == "dataset"
            else dataset_element.find(".//dataset")
        )
        if dataset is None:
            raise RuntimeError(
                f"BisQue dataset {self._dataset!r} deep view carried no <dataset> element"
            )
        members: list[str] = []
        for value in dataset.findall("value"):
            text = str(value.text or "").strip()
            if text:
                members.append(urllib_parse.urljoin(self._root_url + "/", text))
        if not members:
            raise RuntimeError(f"BisQue dataset {self._dataset!r} has no members")
        return members

    def _dataset_uri(self) -> str:
        matches: list[str] = []
        for element in self._paged_resources("dataset", [("query", self._dataset)]):
            if str(element.get("name") or "").strip() != self._dataset:
                continue
            uri = str(element.get("uri") or "").strip()
            if not uri:
                continue
            resolved = urllib_parse.urljoin(self._root_url + "/", uri)
            if resolved not in matches:
                matches.append(resolved)
        if not matches:
            raise RuntimeError(f"BisQue dataset {self._dataset!r} not found at {self._root_url}")
        if len(matches) > 1:
            raise RuntimeError(
                f"BisQue dataset name {self._dataset!r} is ambiguous ({len(matches)} matches: "
                f"{matches})"
            )
        return matches[0]

    def _paged_resources(
        self, resource_type: str, params: list[tuple[str, str]]
    ) -> Iterator[ET.Element]:
        """data_service listing paginated to exhaustion (mirrors bisque.go
        searchURL/countAllSearchResults) — never a silent truncation."""
        offset = 0
        while True:
            page = list(params)
            page.append(("wpublic", "owner,shared"))
            page.append(("limit", str(self.PAGE_LIMIT)))
            if offset:
                page.append(("offset", str(offset)))
            url = f"{self._root_url}/data_service/{resource_type}/?{urllib_parse.urlencode(page)}"
            root = ET.fromstring(self._get(url))
            elements = [root] if root.tag == resource_type else root.findall(resource_type)
            yield from elements
            if len(elements) < self.PAGE_LIMIT:
                return
            offset += self.PAGE_LIMIT

    def _pool_label(self) -> str:
        return f"tag_query={self._tag_query!r}" if self._tag_query else repr(self._dataset)

    # ------------------------------------------------------------------ wire

    def _fetch_deep(self, resource_uri: str) -> ET.Element:
        parsed = urllib_parse.urlsplit(resource_uri)
        query = [
            (key, value) for key, value in urllib_parse.parse_qsl(parsed.query) if key != "view"
        ]
        query.append(("view", "deep"))
        deep_url = urllib_parse.urlunsplit(
            (parsed.scheme, parsed.netloc, parsed.path, urllib_parse.urlencode(query), "")
        )
        return ET.fromstring(self._get(deep_url))

    def _open(self, url: str) -> Any:
        request = urllib_request.Request(url, headers=dict(self._headers))
        try:
            return urllib_request.urlopen(
                request, timeout=self._timeout, context=_bisque_ssl_context(url)
            )
        except urllib_error.HTTPError as exc:
            if exc.code in (401, 403):
                raise RuntimeError(
                    f"BisQue rejected the configured credentials (HTTP {exc.code}); check "
                    "ULTRA_TRAINING_BISQUE_USERNAME/PASSWORD (or the ULTRA_CONTROL_ pair)"
                ) from exc
            raise RuntimeError(f"BisQue request failed with HTTP {exc.code}: {url}") from exc

    def _get(self, url: str) -> bytes:
        with self._open(url) as response:
            return response.read()

    def _download(self, url: str, destination: Path) -> None:
        partial = destination.with_name(destination.name + ".part")
        with self._open(url) as response, partial.open("wb") as handle:
            shutil.copyfileobj(response, handle, 1024 * 1024)
        partial.replace(destination)


def _bisque_ssl_context(url: str) -> ssl.SSLContext | None:
    """Python's bundled OpenSSL trust store can reject the BisQue TLS chain (verified
    live: CERTIFICATE_VERIFY_FAILED on macOS + python.org builds where the
    system curl succeeds) — certifi's bundle validates it. HTTP URLs need none."""
    if not url.lower().startswith("https:"):
        return None
    import certifi

    return ssl.create_default_context(cafile=certifi.where())


def _config_value(value: Any, *env_names: str) -> str:
    text = str(value).strip() if value is not None else ""
    if text:
        return text
    for name in env_names:
        text = str(os.getenv(name) or "").strip()
        if text:
            return text
    return ""


def resolve_frame_source(ctx: MaterializeContext) -> FrameSource:
    # Job params override; the env pair is DEPLOYMENT config — the sync
    # dispatch is deliberately parameterless (the UI never chooses a data
    # source), so where frames come from is a per-worker install fact,
    # exactly like the fleet BisQue credentials will be.
    params = dict(ctx.params or {})
    kind = (
        str(params.get("frame_source") or os.getenv("ULTRA_TRAINING_FRAME_SOURCE") or "")
        .strip()
        .lower()
    )
    root = str(
        params.get("frame_source_dir") or os.getenv("ULTRA_TRAINING_FRAME_SOURCE_DIR") or ""
    ).strip()
    if kind in ("", "local_directory") and root:
        return LocalDirectoryFrameSource(root)
    if kind == "bisque":
        return BisqueFrameSource(
            dataset=str(params.get("bisque_dataset") or "").strip() or None,
            tag_query=str(params.get("bisque_tag_query") or "").strip() or None,
            cache_dir=root or None,
        )
    raise ValueError(
        "no frame source configured: set params.frame_source_dir / "
        "ULTRA_TRAINING_FRAME_SOURCE_DIR (local_directory) or "
        "frame_source='bisque'"
    )


def frame_stem(name: str) -> str:
    for suffix in (".JPG", ".jpg", ".JPEG", ".jpeg"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_frame_exif(image_path: Path) -> tuple[bool, dict[str, Any] | None]:
    """Step 1a — runs BEFORE tiling, for BOTH purposes; tiles are EXIF-stripped
    downstream, so any geometry not captured here is gone (plan 5 step 1a).

    Returns ``(exif_present, footprint_geom_v1 | None)`` with the v1 fields
    ``{center_lat, center_lon, alt_msl, gps_ts, camera, focal_mm, sensor_wh_mm,
    footprint_polygon: None, agl_m: None}``.
    """
    gps = read_exif_gps(image_path)
    camera: str | None = None
    focal_mm: float | None = None
    gps_ts: str | None = None
    try:
        with Image.open(image_path) as image:
            exif = image.getexif()
            if exif:
                make = str(exif.get(_EXIF_MAKE) or "").strip()
                model = str(exif.get(_EXIF_MODEL) or "").strip()
                camera = " ".join(part for part in (make, model) if part) or None
                gps_ts = str(exif.get(_EXIF_DATETIME) or "").strip() or None
                ifd: Any = {}
                with contextlib.suppress(Exception):
                    ifd = exif.get_ifd(_EXIF_IFD)
                if ifd:
                    gps_ts = str(ifd.get(_EXIF_DATETIME_ORIGINAL) or gps_ts or "").strip() or None
                    raw_focal = ifd.get(_EXIF_FOCAL_LENGTH)
                    if raw_focal is not None:
                        with contextlib.suppress(TypeError, ValueError):
                            focal_mm = float(raw_focal)
    except Exception:
        logger.warning("EXIF read failed for %s", image_path, exc_info=True)
    if gps is None:
        return False, None
    footprint = {
        "center_lat": float(gps["lat"]),
        "center_lon": float(gps["lon"]),
        "alt_msl": float(gps["alt"]) if "alt" in gps else None,
        "gps_ts": gps_ts,
        "camera": camera,
        "focal_mm": focal_mm,
        "sensor_wh_mm": None,
        "footprint_polygon": None,
        "agl_m": None,
    }
    return True, footprint
