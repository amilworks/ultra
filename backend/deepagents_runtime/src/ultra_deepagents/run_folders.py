"""The folders that a run's own code can change while the worker uses them.

Code in the sandbox writes ``/workspace`` and ``/outputs``, and the worker reads and writes in the
same folders from outside. What was a file a moment ago can be a link, a pipe or a folder now. So the
worker goes through ``RunFolder``: it follows no link below the folder, opens regular files only and
never waits for a pipe.

Beside the runs' folders, on the same disk, is ``PRIVATE_FOLDER``, which the sandbox does not see.
There the worker finishes what it then moves into a run's folder in one step, and there it keeps its
own files about a run. ``cleanup_expired_code_workspaces`` removes what is left there.
"""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import stat
import tempfile
import uuid
from collections.abc import Callable, Iterator
from io import BufferedReader
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from ultra_deepagents.safe_storage import open_directory_chain_no_follow

PRIVATE_FOLDER = ".private"

# Folders further down are not read, so that no tree can keep the worker busy for long.
_DEEPEST_FOLDER = 64
# What a rename answers when a folder is in the way, or when something is in the way of a folder.
_IN_THE_WAY = {errno.EISDIR, errno.ENOTDIR, errno.ENOTEMPTY, errno.EEXIST}
_TRIES_TO_REPLACE = 100


class Found(NamedTuple):
    """What a folder holds, as names relative to the run's folder, sorted folder by folder."""

    files: list[str]
    # Links, pipes and the like, folders that cannot be read, and names that are no text.
    others: list[str]


class RunFolder:
    """One folder that a run's code can write. The folder itself is trusted, nothing below it is.

    All names are relative to the folder, also in the errors.
    """

    def __init__(self, path: str | Path) -> None:
        # Unlike Path.resolve, this does not raise for links that lead in a circle.
        self.path = Path(os.path.realpath(path))

    def open(self, name: str) -> BufferedReader:
        """Open a regular file to read it. Raises OSError for everything else."""
        folders, leaf = _split(name)
        # O_NONBLOCK: opening a pipe would wait for somebody to write to it.
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        with errors_about(name):
            with open_directory_chain_no_follow(self.path, folders) as folder:
                descriptor = os.open(leaf, flags, dir_fd=folder)
            mode = os.fstat(descriptor).st_mode
            if not stat.S_ISREG(mode):
                os.close(descriptor)
                code = errno.EISDIR if stat.S_ISDIR(mode) else errno.EINVAL
                raise OSError(code, os.strerror(code))
        return os.fdopen(descriptor, "rb")

    def scan(
        self,
        start: str = "",
        *,
        recursive: bool = False,
        enter: Callable[[str], bool] = lambda _name: True,
    ) -> Found:
        """What the folder ``start`` holds. One that is missing, or is a link, holds nothing.

        With ``recursive``, the folders below are read as well, if ``enter`` agrees to their name.
        """
        files: list[tuple[str, ...]] = []
        others: list[tuple[str, ...]] = []
        first = PurePosixPath(start).parts
        unread = [first]
        while unread:
            parts = unread.pop()
            try:
                if len(parts) > _DEEPEST_FOLDER:
                    raise OSError(errno.ENAMETOOLONG, "Too many folders in one another")
                with (
                    open_directory_chain_no_follow(self.path, parts) as folder,
                    os.scandir(folder) as entries,
                ):
                    for entry in entries:
                        path = (*parts, entry.name)
                        if not _is_text(entry.name):
                            others.append(path)
                        elif entry.is_dir(follow_symlinks=False):
                            if recursive and enter(entry.name):
                                unread.append(path)
                        elif entry.is_file(follow_symlinks=False):
                            files.append(path)
                        else:
                            others.append(path)
            except OSError:
                if parts != first:
                    others.append(parts)
        return Found(*(["/".join(path) for path in sorted(paths)] for paths in (files, others)))

    @contextlib.contextmanager
    def private(self) -> Iterator[Path]:
        """A new folder that the run's code cannot reach, for something that is not finished yet."""
        folder = Path(tempfile.mkdtemp(dir=_private_area(self.path)))
        try:
            yield folder
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def put(self, new: Path, name: str) -> Path:
        """Move a file or a folder out of ``private`` to ``name``, in one step.

        What has this name is replaced. A link is replaced itself, not what it leads to.
        """
        with errors_about(name), self._folder_of(name) as (folder, leaf):
            for tries_left in reversed(range(_TRIES_TO_REPLACE)):
                try:
                    os.rename(new, leaf, dst_dir_fd=folder)
                    break
                except OSError as error:
                    if error.errno not in _IN_THE_WAY or not tries_left:
                        raise
                # Another call may have been faster, or may put something there again.
                with contextlib.suppress(FileNotFoundError):
                    os.rename(leaf, new.with_name(uuid.uuid4().hex), src_dir_fd=folder)
        return self.path / name

    @contextlib.contextmanager
    def replace(self, name: str) -> Iterator[Path]:
        """A private place for a new file or folder. It gets ``name`` when the block ends well."""
        with errors_about(name), self.private() as private:
            yield private / "new"
            self.put(private / "new", name)

    def write(self, name: str, data: bytes) -> Path:
        """Write a file, in place of what has this name. A file passes its permissions on."""
        with self.replace(name) as new:
            new.write_bytes(data)
            with contextlib.suppress(OSError), self.open(name) as old:
                new.chmod(os.fstat(old.fileno()).st_mode & 0o777)
        return self.path / name

    def write_once(self, name: str, data: bytes) -> Path:
        """Write a file that nothing replaces. Raises FileExistsError if its name is taken, unless
        by a file with the same bytes."""
        with (
            errors_about(name),
            self.private() as private,
            self._folder_of(name) as (folder, leaf),
        ):
            new = private / "new"
            with new.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(new, leaf, dst_dir_fd=folder, follow_symlinks=False)
            except FileExistsError:
                if not self._holds(name, data):
                    raise
        return self.path / name

    def _holds(self, name: str, data: bytes) -> bool:
        try:
            with self.open(name) as stream:
                return stream.read(len(data) + 1) == data
        except OSError:
            return False

    @contextlib.contextmanager
    def _folder_of(self, name: str) -> Iterator[tuple[int, str]]:
        """The folder that ``name`` belongs in, open, and made if it was missing."""
        folders, leaf = _split(name)
        self.path.mkdir(parents=True, exist_ok=True)
        with open_directory_chain_no_follow(
            self.path, folders, create=True, mode=0o777, durable=False
        ) as folder:
            yield folder, leaf


@contextlib.contextmanager
def errors_about(name: str) -> Iterator[None]:
    """Let an error name the file as the run knows it, and no path on this host."""
    try:
        yield
    except OSError as error:
        # copytree has no single reason. It lists every file with its paths.
        reason = error.strerror or "Not everything could be copied"
        raise OSError(error.errno or errno.EIO, reason, name) from error


def copy_open_file(source: BufferedReader, path: Path) -> None:
    """Copy a file with its time and its permissions."""
    with path.open("wb") as copy:
        shutil.copyfileobj(source, copy)
    status = os.fstat(source.fileno())
    path.chmod(status.st_mode & 0o777 | 0o600)
    os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns))


def private_run_folder(workspace: str | Path) -> Path:
    """Where the worker keeps its own files about a run, which the run's code must not change.

    Who asks for the folder uses it, so the clean-up counts its age from then.
    """
    path = Path(workspace)
    folder = _private_area(path) / path.name
    folder.mkdir(mode=0o700, exist_ok=True)
    os.utime(folder)
    return folder


def _private_area(beside: Path) -> Path:
    area = beside.parent / PRIVATE_FOLDER
    area.mkdir(mode=0o700, parents=True, exist_ok=True)
    return area


def _split(name: str) -> tuple[tuple[str, ...], str]:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise ValueError("not a name below the run's folder")
    return path.parts[:-1], path.name


def _is_text(name: str) -> bool:
    # Python keeps the bytes of a name that are no UTF-8 as characters that nothing else accepts.
    return name.encode(errors="ignore").decode() == name
