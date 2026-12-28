"""Publishing the pyramid of a source: nobody ever sees a wrong or an unfinished one.

A pyramid is a file that never changes, named by its digest. The manifest beside it is the commit
record: a reader trusts only what the manifest names. One job at a time works for a resource (the
work lock), in a staging directory of its own. The publication lock, which a deletion takes as
well, is held only to answer from what is there and to commit, so a deletion never waits for a
conversion.

A commit changes several names. A journal in the staging directory says which ones, and with it
the next job finishes or undoes what a killed one has begun.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

from ultra_deepagents.derivatives.errors import (
    DerivativeJobError,
    DeterministicDerivativeError,
    TransientDerivativeError,
    is_transient_io_error,
)
from ultra_deepagents.derivatives.files import (
    FileIdentity,
    current_identity,
    digest_file,
    digest_open_file,
    encode_record,
    fsync_directory,
    open_regular,
    parse_strict_json,
    read_regular,
    same_open_file,
    write_atomic,
    write_new,
)
from ultra_deepagents.derivatives.locks import DerivativeTarget, publication_lock, work_lock
from ultra_deepagents.imaging.convert import PyramidSpec
from ultra_deepagents.imaging.derivative_manifest import (
    artifact_basename,
    artifact_digest,
    derived_capabilities,
    encode_manifest,
    fits_readers,
    manifest_path,
    manifest_statement,
    read_manifest,
    semantic_fingerprint,
)
from ultra_deepagents.safe_storage import open_directory_chain_no_follow

FORCE_RECORD_SCHEMA = "ultra.image-pyramid-force-record.v1"
JOURNAL_SCHEMA = "ultra.image-pyramid-publication-journal.v2"
_MAX_RECORD_BYTES = 4096
# What a killed job can leave in its staging directory. ``request.json`` is there to stay.
_LEFTOVERS = (
    "artifact.tif",
    "artifact.tif.transcode.ome.tif",
    "manifest.tmp",
    "publish.link",
    "recovery.link",
    "journal.tmp",
    "journal.json",
    "request.tmp",
)

T = TypeVar("T")
ViewerInfoFn = Callable[[str], dict[str, Any]]
# Writes the pyramid of the source to a path. Gives what it knows about the scene it took, in the
# words of the manifest's ``producer``, or None if the source is a tiled pyramid itself.
ProduceFn = Callable[[str, PyramidSpec], dict[str, Any] | None]


@dataclass(frozen=True)
class PyramidRequest:
    """One generation of a source, named by the digest and the size that the catalog has."""

    target: DerivativeTarget
    source_sha256: str
    source_size_bytes: int
    spec: PyramidSpec
    force_id: str = ""  # names the request to convert once more, whatever is published


@dataclass(frozen=True)
class _Plan:
    """What is going to be published, settled before anything is converted."""

    target: DerivativeTarget
    generation: FileIdentity
    statement: dict[str, Any]
    force_id: str

    @property
    def derived(self) -> Path:
        return manifest_path(self.target).parent

    @property
    def staging(self) -> Path:
        return self.target.upload_root.joinpath(*_staging_names(self.target))

    def require_source(self) -> None:
        self.target.require_unchanged(self.generation)


@dataclass
class _Artifact:
    """A pyramid that is kept open from the check of its bytes until the commit is over.

    Hashing takes long, so it is done before the publication lock is taken. Under the lock it is
    enough that nobody wrote to the open file and that its names lead to it.
    """

    path: Path  # where it is, or will be, published
    descriptor: int
    identity: FileIdentity

    def require_at(self, *names: Path) -> None:
        for info in (os.fstat(self.descriptor), *(name.lstat() for name in names)):
            if FileIdentity.of(info) != self.identity:
                raise ValueError("this is not the pyramid that was checked")

    def renew(self) -> None:
        """Accept that this job gave the file a name or took one away: only its ctime differs."""
        now = FileIdentity.of(os.fstat(self.descriptor))
        if now._replace(ctime_ns=self.identity.ctime_ns) != self.identity:
            raise ValueError("the pyramid was written to after it was checked")
        self.identity = now


@dataclass(frozen=True)
class _Publication:
    """A pyramid and the bytes of the manifest that names it."""

    artifact: _Artifact
    manifest: bytes


def publish_pyramid(
    request: PyramidRequest,
    *,
    reader: str,
    source_viewer_info: ViewerInfoFn,
    viewer_info: ViewerInfoFn,
    produce: ProduceFn,
) -> dict[str, Any]:
    """Give the source its pyramid, unless an earlier delivery of the same job has done so.

    ``source_viewer_info`` is what the ``reader`` of the source says about it, ``viewer_info``
    what the image service says about the pyramid.
    """
    target = request.target
    with work_lock(target, "pyramid"):
        with _staging(target, create=True):
            _clean_staging(target)
        plan = _plan(request, reader, source_viewer_info)
        published = _replay(plan, viewer_info)
        if published is not None:
            return _result(target, published, "replayed")
        try:
            published = _publish(plan, viewer_info, produce)
            _clean_staging(target)
        except BaseException:
            with suppress(DerivativeJobError):
                _clean_staging(target)
            raise
    if published is None:
        return _result(target, None, "skipped_native_pyramid_no_manifest")
    return _result(target, published, "succeeded")


def _result(target: DerivativeTarget, published: Path | None, status: str) -> dict[str, Any]:
    return {
        "resource_id": target.resource_id,
        "derived_path": None if published is None else str(published),
        "status": status,
    }


def _plan(request: PyramidRequest, reader: str, source_viewer_info: ViewerInfoFn) -> _Plan:
    target = request.target
    generation = target.verify_source(request.source_sha256, request.source_size_bytes)
    semantics = _described(source_viewer_info, target.source, "source", semantic_fingerprint)
    target.require_unchanged(generation)
    statement = manifest_statement(
        semantics,
        reader=reader,
        spec=request.spec,
        source_sha256=request.source_sha256,
        source_size_bytes=request.source_size_bytes,
    )
    if not fits_readers(target, statement):
        raise DeterministicDerivativeError("manifest_too_large")
    return _Plan(target, generation, statement, request.force_id)


def _described(
    viewer_info: ViewerInfoFn, path: Path, role: str, parse: Callable[[dict[str, Any]], T]
) -> T:
    """What ``parse`` takes from the viewer info of a file."""
    try:
        info = dict(viewer_info(str(path)))
    except DerivativeJobError:
        raise
    except Exception as exc:
        raise TransientDerivativeError(f"{role}_viewer_info_unavailable") from exc
    if not info:
        raise TransientDerivativeError(f"{role}_viewer_info_unavailable")
    if info.get("kind") == "unsupported" or info.get("decodable") is False:
        raise DeterministicDerivativeError("unsupported_source")
    try:
        return parse(info)
    except ValueError as exc:
        raise TransientDerivativeError(f"{role}_viewer_info_invalid") from exc


@contextmanager
def _storage_errors(*, retry: str, otherwise: DerivativeJobError | None = None) -> Iterator[None]:
    """Give a failure of the storage a code: ``retry`` if the disk is full or does not answer,
    ``otherwise`` if a file is not what it was. Without ``otherwise`` it is always ``retry``."""
    try:
        yield
    except (OSError, ValueError) as exc:
        if otherwise is None or is_transient_io_error(exc):
            raise TransientDerivativeError(retry) from exc
        raise otherwise from exc


def _replay(plan: _Plan, viewer_info: ViewerInfoFn) -> Path | None:
    """The published pyramid, if it is the one that this job would make and is still whole."""
    try:
        payload, manifest = read_manifest(plan.target)
        entry, capabilities = manifest["artifact"], manifest.get("capabilities")
        if payload != encode_manifest(plan.statement, entry, capabilities):
            return None
        if plan.force_id and not _answers(plan, payload):
            return None
        artifact = manifest_path(plan.target).with_name(entry["basename"])
        sha256, identity = digest_file(artifact, label="derived pyramid")
        if (sha256, identity.size_bytes) != (entry["sha256"], entry["size_bytes"]):
            return None
        try:
            info = dict(viewer_info(str(artifact)))
            served = derived_capabilities(info, plan.statement["semantics"])
        except Exception:  # what cannot be read is made again
            served = None
        plan.require_source()
        if served is None or served != capabilities:
            return None
        with publication_lock(plan.target):
            plan.require_source()
            if current_identity(artifact, label="derived pyramid") != identity:
                return None
        return artifact
    except OSError as exc:
        if is_transient_io_error(exc):
            raise TransientDerivativeError("artifact_io_unavailable") from exc
        return None
    except ValueError:
        return None


def _publish(plan: _Plan, viewer_info: ViewerInfoFn, produce: ProduceFn) -> Path | None:
    """Make the pyramid and commit it. None if the source does not need one."""
    plan.derived.mkdir(parents=True, exist_ok=True)
    staged = plan.staging / "artifact.tif"
    staged.touch(mode=0o600, exist_ok=False)
    if not _produce(plan, staged, produce):
        return None
    with _verified(plan, staged, viewer_info) as new, _published(plan.target) as prior:
        _write_journal(plan, new, prior)
        with _storage_errors(retry="manifest_io_unavailable"):
            write_new(plan.staging / "manifest.tmp", new.manifest, mode=0o644)
        _commit(plan, staged, new, prior)
        return new.artifact.path


def _produce(plan: _Plan, staged: Path, produce: ProduceFn) -> bool:
    """Convert the source, or find out that it is a tiled pyramid itself."""
    scene = produce(str(staged), PyramidSpec(**plan.statement["conversion_spec"]["effective"]))
    if scene is None:
        with publication_lock(plan.target):
            plan.require_source()
        return False
    producer = plan.statement["producer"]
    if any(producer[key] != value for key, value in scene.items()):
        raise DeterministicDerivativeError("producer_scene_mismatch")
    return True


@contextmanager
def _verified(plan: _Plan, staged: Path, viewer_info: ViewerInfoFn) -> Iterator[_Publication]:
    """The pyramid that was made and its manifest, if it shows what the source shows."""
    changed = DeterministicDerivativeError("conversion_artifact_changed")
    semantics = plan.statement["semantics"]
    plan.require_source()
    if not staged.exists():
        raise DeterministicDerivativeError("conversion_artifact_missing")
    with _storage_errors(retry="artifact_io_unavailable", otherwise=changed):
        descriptor, _ = open_regular(staged, label="converted pyramid")
    try:
        with _storage_errors(retry="artifact_io_unavailable", otherwise=changed):
            os.fchmod(descriptor, 0o644)
            identity = FileIdentity.of(os.fstat(descriptor))
        capabilities = _described(
            viewer_info, staged, "derived", partial(derived_capabilities, source=semantics)
        )
        plan.require_source()
        if capabilities is None:
            raise DeterministicDerivativeError("derived_semantics_mismatch")
        with _storage_errors(retry="artifact_io_unavailable", otherwise=changed):
            sha256 = digest_open_file(descriptor)
            os.fsync(descriptor)
            basename = artifact_basename(plan.target, sha256)
            artifact = _Artifact(plan.derived / basename, descriptor, identity)
            artifact.require_at(staged)
        entry = {"basename": basename, "size_bytes": identity.size_bytes, "sha256": sha256}
        yield _Publication(artifact, encode_manifest(plan.statement, entry, capabilities))
    finally:
        os.close(descriptor)


@contextmanager
def _published(target: DerivativeTarget) -> Iterator[_Publication | None]:
    """What is published until now, if its pyramid is whole, so that it can be brought back.

    It may come from another generation of the source or from other options.
    """
    with ExitStack() as descriptors:
        prior = None
        try:
            payload, manifest = read_manifest(target)
            entry = manifest["artifact"]
            path = manifest_path(target).with_name(entry["basename"])
            descriptor, identity = open_regular(path, label="published pyramid")
            descriptors.callback(os.close, descriptor)
            artifact = _Artifact(path, descriptor, identity)
            sha256 = digest_open_file(descriptor)
            artifact.require_at(path)
            if (sha256, identity.size_bytes) == (entry["sha256"], entry["size_bytes"]):
                prior = _Publication(artifact, payload)
        except (OSError, ValueError) as exc:
            if is_transient_io_error(exc):
                raise TransientDerivativeError("manifest_io_unavailable") from exc
        yield prior


def _commit(plan: _Plan, staged: Path, new: _Publication, prior: _Publication | None) -> None:
    """Replace what is published by the new pyramid, or leave everything as it was."""
    recovery = plan.staging / "recovery.link"
    with publication_lock(plan.target):
        plan.require_source()
        if prior is not None:
            conflict = DeterministicDerivativeError("immutable_artifact_conflict")
            with _storage_errors(retry="artifact_io_unavailable", otherwise=conflict):
                _keep(prior.artifact, recovery)
        _expose(plan, staged, new.artifact)
        try:
            if prior is not None and prior.artifact.path == new.artifact.path:
                prior.artifact.renew()
                prior.artifact.require_at(recovery)
            _switch(plan, staged, new)
        except BaseException:
            with _storage_errors(retry="manifest_rollback_unavailable"):
                _roll_back(manifest_path(plan.target), new.artifact, prior, recovery)
            raise
        if prior is not None and prior.artifact.path != new.artifact.path:
            _remove_superseded(prior.artifact)


def _keep(prior: _Artifact, recovery: Path) -> None:
    """Give a published pyramid a second name, from which its public one can be restored."""
    prior.require_at(prior.path)
    os.link(prior.path, recovery, follow_symlinks=False)
    prior.renew()
    prior.require_at(prior.path, recovery)


def _expose(plan: _Plan, staged: Path, artifact: _Artifact) -> None:
    """Give the new pyramid its public name, whatever file has that name now."""
    link = plan.staging / "publish.link"
    os.link(staged, link, follow_symlinks=False)
    if not same_open_file(artifact.descriptor, link):
        raise DeterministicDerivativeError("conversion_artifact_changed")
    os.replace(link, artifact.path)


def _switch(plan: _Plan, staged: Path, new: _Publication) -> None:
    """Make the manifest of the new pyramid the one that readers follow."""
    artifact = new.artifact
    changed = DeterministicDerivativeError("conversion_artifact_changed")
    with _storage_errors(retry="artifact_io_unavailable", otherwise=changed):
        artifact.renew()
    if not same_open_file(artifact.descriptor, artifact.path):
        raise DeterministicDerivativeError("immutable_artifact_conflict")
    with _storage_errors(retry="artifact_io_unavailable"):
        fsync_directory(plan.derived)
    plan.require_source()
    with _storage_errors(retry="artifact_io_unavailable", otherwise=changed):
        artifact.require_at(staged, artifact.path)
    with _storage_errors(retry="manifest_io_unavailable", otherwise=changed):
        os.replace(plan.staging / "manifest.tmp", manifest_path(plan.target))
    plan.require_source()
    changed_since = TransientDerivativeError("artifact_publication_changed")
    with _storage_errors(retry="artifact_io_unavailable", otherwise=changed_since):
        artifact.require_at(staged, artifact.path)
    with _storage_errors(retry="manifest_io_unavailable", otherwise=changed):
        fsync_directory(plan.derived)
    # Last, so that it never vouches for a manifest that a power failure could undo.
    with _storage_errors(retry="manifest_io_unavailable"), _staging(plan.target) as staging:
        _write_private(staging, "request", _force_record(plan.force_id, new.manifest))


def _roll_back(
    manifest: Path, artifact: _Artifact, prior: _Publication | None, recovery: Path
) -> None:
    """Bring back what was published before. If that is not possible, nothing is published."""
    restored = False
    if prior is not None:
        with suppress(OSError, ValueError):
            _restore(prior.artifact, recovery)
            write_atomic(manifest, prior.manifest, infix="rollback-")
            restored = True
    if not restored:
        manifest.unlink(missing_ok=True)
    if prior is None or prior.artifact.path != artifact.path:
        with suppress(FileNotFoundError):
            if same_open_file(artifact.descriptor, artifact.path):
                artifact.path.unlink()
    fsync_directory(manifest.parent)


def _restore(prior: _Artifact, recovery: Path) -> None:
    prior.require_at(recovery)
    with suppress(OSError, ValueError):
        prior.require_at(prior.path)
        return
    os.replace(recovery, prior.path)
    prior.renew()
    prior.require_at(prior.path)


def _remove_superseded(prior: _Artifact) -> None:
    try:
        prior.require_at(prior.path)
        prior.path.unlink()
        fsync_directory(prior.path.parent)
    except OSError as exc:
        raise TransientDerivativeError("artifact_reclamation_unavailable") from exc
    except ValueError as exc:
        raise DeterministicDerivativeError("immutable_artifact_conflict") from exc


def _staging_names(target: DerivativeTarget) -> tuple[str, ...]:
    return (".staging", target.resource_id, "pyramid")


def _staging(target: DerivativeTarget, *, create: bool = False) -> AbstractContextManager[int]:
    return open_directory_chain_no_follow(target.upload_root, _staging_names(target), create=create)


def _write_private(staging: int, name: str, record: dict[str, Any]) -> None:
    """Replace ``<name>.json`` in the staging directory in one durable step."""
    write_new(f"{name}.tmp", encode_record(record), mode=0o600, dir_fd=staging)
    os.replace(f"{name}.tmp", f"{name}.json", src_dir_fd=staging, dst_dir_fd=staging)
    os.fsync(staging)


def _force_record(force_id: str, manifest: bytes) -> dict[str, Any]:
    """Says which request the published manifest is the answer to."""
    return {
        "schema": FORCE_RECORD_SCHEMA,
        "force_id": force_id,
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
    }


def _answers(plan: _Plan, manifest: bytes) -> bool:
    """Whether the published manifest is what this forced job has asked for."""
    try:
        with _staging(plan.target) as staging:
            record = read_regular(
                "request.json", label="force record", max_bytes=_MAX_RECORD_BYTES, dir_fd=staging
            )
        return record == encode_record(_force_record(plan.force_id, manifest))
    except (OSError, ValueError) as exc:
        if is_transient_io_error(exc):
            raise TransientDerivativeError("manifest_io_unavailable") from exc
        return False


def _write_journal(plan: _Plan, new: _Publication, prior: _Publication | None) -> None:
    record = {
        "schema": JOURNAL_SCHEMA,
        "artifact_basename": new.artifact.path.name,
        "previous_artifact_basename": "" if prior is None else prior.artifact.path.name,
        "force_id": plan.force_id,
        "manifest_sha256": hashlib.sha256(new.manifest).hexdigest(),
    }
    with _staging(plan.target) as staging:
        _write_private(staging, "journal", record)


def _clean_staging(target: DerivativeTarget) -> None:
    """Settle the commit that a job was in, and remove what the job left."""
    try:
        with _staging(target) as staging:
            _settle_journal(target, staging)
            for name in _LEFTOVERS:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=staging)
            os.fsync(staging)
    except FileNotFoundError:
        return
    except (OSError, ValueError) as exc:
        raise TransientDerivativeError("publication_recovery_unavailable") from exc


def _settle_journal(target: DerivativeTarget, staging: int) -> None:
    """Finish the commit that the journal describes if its manifest is there, or else undo it.

    Only pyramids that the journal names are removed, and never the one that is published.
    """
    try:
        payload = read_regular(
            "journal.json",
            label="publication journal",
            max_bytes=_MAX_RECORD_BYTES,
            dir_fd=staging,
        )
    except FileNotFoundError:
        return
    journal = parse_strict_json(payload)
    if journal.get("schema") != JOURNAL_SCHEMA:
        raise ValueError("unsupported publication journal")
    names = [journal.get("artifact_basename"), journal.get("previous_artifact_basename")]
    for name in filter(None, names):
        artifact_digest(target, name)
    manifest, published = b"", None
    with (
        suppress(FileNotFoundError),  # somebody removed everything that was derived
        open_directory_chain_no_follow(target.upload_root, ("derived",)) as derived,
    ):
        with suppress(FileNotFoundError):
            manifest, content = read_manifest(target, dir_fd=derived)
            published = content["artifact"]["basename"]
        for name in names:
            if name and name != published:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=derived)
        os.fsync(derived)
    record = _force_record(journal.get("force_id", ""), manifest)
    if record["force_id"] and record["manifest_sha256"] == journal.get("manifest_sha256"):
        with suppress(FileNotFoundError):
            os.unlink("request.tmp", dir_fd=staging)
        _write_private(staging, "request", record)
