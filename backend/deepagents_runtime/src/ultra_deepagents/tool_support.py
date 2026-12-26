"""What the agent's tools share: how they answer, how they fail, and how they find a run's files."""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import stat
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, BinaryIO, Concatenate, ParamSpec

from langgraph.errors import GraphBubbleUp

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.control_plane import ControlPlaneError, TimedOut, Unavailable
from ultra_deepagents.safe_storage import open_directory_chain_no_follow

logger = logging.getLogger(__name__)

_P = ParamSpec("_P")
_MAX_PATH_CHARS_IN_MESSAGE = 200
_REFUSAL_CODES = {
    400: "invalid_request",
    401: "access_denied",
    403: "access_denied",
    404: "not_found",
    409: "conflict",
    413: "too_large",
    422: "invalid_request",
    429: "rate_limited",
    501: "not_configured",
}


class ToolFailure(Exception):  # noqa: N818 - an answer to the model, not a fault of the program
    """A tool could not do what the model asked, and says why.

    The model acts on ``code`` and reads ``message``, which may be left out. Neither may hold an
    address, a token or a path on this host.
    """

    def __init__(self, code: str, message: str = "", *, retryable: bool = False) -> None:
        super().__init__(message or code)
        self.code = code
        self.message = message
        self.retryable = retryable

    @classmethod
    def of(cls, error: ControlPlaneError) -> ToolFailure:
        """The control plane's failure as the model reads it, with the server's own reason."""
        if isinstance(error, TimedOut):
            code = "timeout"
        elif isinstance(error, Unavailable):
            code = "unavailable"
        else:
            code = _REFUSAL_CODES.get(error.status or 0, "service_error")
        return cls(code, error.reason, retryable=error.retryable)

    def as_dict(self) -> dict[str, Any]:
        answer: dict[str, Any] = {"ok": False, "error": self.code, "retryable": self.retryable}
        if self.message:
            answer["message"] = self.message
        return answer


def tool_result(method: Callable[Concatenate[Any, _P], Any]) -> Callable[Concatenate[Any, _P], str]:
    """Let a tool's method return its result, or raise, and give the model text for either.

    Every failure becomes text here and nowhere else: an exception that leaves a tool ends the whole
    run. What is not a ``ToolFailure`` or the control plane's own refusal is a fault of the program.
    It is logged, and the model learns no more than that.

    The run named in the log comes from the tool's ``runtime`` argument, or else from the ``context``
    of the object that the method belongs to.
    """

    @functools.wraps(method)
    def answer(self: Any, *args: _P.args, **kwargs: _P.kwargs) -> str:
        try:
            result = method(self, *args, **kwargs)
            return result if isinstance(result, str) else _as_text(result)
        except GraphBubbleUp:  # the graph's own way out of a tool, for example to ask the user
            raise
        except ToolFailure as error:
            failure = error
        except ControlPlaneError as error:
            failure = ToolFailure.of(error)
        except Exception:
            context = getattr(kwargs.get("runtime", self), "context", None)
            run_id = getattr(context, "run_id", "unknown")
            logger.exception("Tool %s failed in run %s", method.__name__, run_id)
            failure = ToolFailure("internal_error", "internal error")
        return _as_text(failure.as_dict())

    return answer


def _as_text(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, default=str)


def string_list(value: Iterable[Any] | str | None, *, separator: str = "") -> list[str]:
    """The items of a list, which the model may also write as one item or as a JSON array.

    With ``separator``, a text such as ``a, b`` is a list too.
    """
    if isinstance(value, str):
        text = value.strip()
        value = text.split(separator) if separator else [text]
        if text.startswith("["):
            with contextlib.suppress(json.JSONDecodeError):
                value = json.loads(text)
    return [item for item in (str(item).strip() for item in value or ()) if item]


class RunPaths:
    """The files of one run, from the paths that the model writes to the files on this host.

    The model knows the run's two folders as ``/workspace`` and ``/outputs``. It may also write the
    host path of a file in them, or in one of the ``uploads`` folders, because some tools answer with
    such paths. No other file can be reached: links are followed only as far as they stay inside.
    """

    def __init__(
        self,
        workspace: str | Path | None,
        outputs: str | Path | None,
        uploads: Iterable[str | Path] = (),
    ) -> None:
        self._workspace = _real(workspace) if workspace else None
        self._outputs = _real(outputs) if outputs else None
        folders = (self._workspace, self._outputs, *(_real(folder) for folder in uploads if folder))
        self._roots = [folder for folder in folders if folder]

    @classmethod
    def of_run(cls, context: AgentRunContext) -> RunPaths:
        return cls(context.workspace_root, context.artifact_root)

    def find(self, path: str) -> Path:
        """The file that the model means. One outside the run's folders is as good as missing."""
        for candidate in self._candidates(path.strip()):
            try:
                file = _real(candidate)
                if self._root_of(file) and file.is_file():
                    return file
            except (OSError, ValueError):  # a name that no file can have
                continue
        raise _no_such_file(path)

    def open(self, file: Path) -> BinaryIO:
        """Open a file that ``find`` returned, but not a link that has taken its place since."""
        root = self._root_of(file)
        if root is not None:
            *folders, name = file.relative_to(root).parts
            # O_NONBLOCK: opening a pipe would wait for somebody to write to it.
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
            try:
                with open_directory_chain_no_follow(root, folders) as folder:
                    descriptor = os.open(name, flags, dir_fd=folder)
            except OSError:
                raise _no_such_file(file.name) from None
            if stat.S_ISREG(os.fstat(descriptor).st_mode):
                return os.fdopen(descriptor, "rb")
            os.close(descriptor)
        raise _no_such_file(file.name)

    def write_output(self, name: str, data: bytes, *, once: bool = False) -> Path:
        """Write ``/outputs/<name>``, in place of a file or a link that has this name.

        With ``once`` nothing is replaced: what has this name must be a file with the same bytes.
        """
        if self._outputs is None:
            raise ToolFailure("no_output_folder", "This run has no /outputs folder.")
        path = self._outputs / name
        *folders, leaf = name.split("/")
        self._outputs.mkdir(parents=True, exist_ok=True)
        with open_directory_chain_no_follow(
            self._outputs, folders, create=True, mode=0o777
        ) as folder:
            if not once:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(leaf, dir_fd=folder)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
            try:
                descriptor = os.open(leaf, flags, 0o666, dir_fd=folder)
            except FileExistsError:
                with self.open(path) as stream:
                    if stream.read(len(data) + 1) == data:
                        return path
                raise ToolFailure("file_exists", f"There is another /outputs/{name}.") from None
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            if once:
                stream.flush()
                os.fsync(descriptor)
        return path

    def _candidates(self, path: str) -> list[Path]:
        """Where the file may be. What is saved in /workspace/outputs is collected into
        /outputs/outputs, and the model uses the names of these folders for one another."""
        workspace, outputs = self._workspace, self._outputs
        in_workspace = [workspace, workspace / "outputs"] if workspace else []
        in_outputs = [outputs, outputs / "outputs"] if outputs else []
        if path.startswith("/workspace/"):
            path, folders = path.removeprefix("/workspace/"), in_workspace
        elif path.startswith("/outputs/"):
            path, folders = path.removeprefix("/outputs/"), in_outputs + in_workspace[::-1]
        elif os.path.isabs(path):
            return [Path(path)]
        else:
            folders = in_workspace + in_outputs
        return [folder / path for folder in folders]

    def _root_of(self, file: Path) -> Path | None:
        return next((root for root in self._roots if file.is_relative_to(root)), None)


def _real(path: str | Path) -> Path:
    # Unlike Path.resolve, this does not raise for links that lead in a circle.
    return Path(os.path.realpath(path))


def _no_such_file(path: str) -> ToolFailure:
    return ToolFailure(
        "file_not_found",
        "There is no such file in this run's folders (/workspace, /outputs): "
        + path[:_MAX_PATH_CHARS_IN_MESSAGE],
    )
