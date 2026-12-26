"""Keeps the tests on this machine, away from the app that runs on it, and out of the repository.

`docker` is a stand-in without a daemon, a test reaches only the servers that it starts itself, and
files with a relative path land in its temporary folder.
"""

from __future__ import annotations

import contextlib
import errno
import os
import re
import shutil
import socket
import subprocess
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

import pytest

REAL_DOCKER = shutil.which("docker")
# Everything here is set once and stays, because threads of the worker can outlive their test.
os.environ["PATH"] = os.pathsep.join([str(Path(__file__).parent / "stand_ins"), os.environ["PATH"]])

# A shell that has loaded .env must not lead the tests to the folders of the running app.
for name in list(os.environ):
    if re.fullmatch(r"(ULTRA|ARTIFACT|UPLOAD|SESSION|RUN_STORE)_\w*(ROOTS?|DIR|PATH)", name):
        del os.environ[name]

# The servers of a test get a port from the system, and these are higher. A lower one belongs to
# something that was there before, such as the control plane and the queue of the running app.
_FIRST_FREE_PORT = 32768
_GIVEN_QUEUE = urlsplit(os.getenv("ULTRA_DEEPAGENTS_TEST_NATS_URL", "")).port

_refused_hosts: list[str] = []
_getaddrinfo = socket.getaddrinfo
_connect = socket.socket.connect
_connect_ex = socket.socket.connect_ex


def _refuse_other_hosts(host: str | bytes | None) -> None:
    name = host.decode() if isinstance(host, bytes) else host or "localhost"
    if name in ("localhost", "0.0.0.0", "::", "::1") or name.startswith("127."):
        return
    # Names that nobody can own (RFC 6761). Tests use them for a server that is away.
    if not name.endswith((".test", ".example", ".invalid")):
        _refused_hosts.append(name)
    raise socket.gaierror(socket.EAI_NONAME, f"the tests do not connect to {name}")


def _refuse_other_servers(address: tuple) -> None:
    host, port = address[:2]
    _refuse_other_hosts(host)
    if port < _FIRST_FREE_PORT and port != _GIVEN_QUEUE:
        # As if nobody was there. The defaults of the settings lead here.
        raise ConnectionRefusedError(errno.ECONNREFUSED, "the tests have not started this server")


def _local_getaddrinfo(host, *args, **kwargs):
    _refuse_other_hosts(host)
    return _getaddrinfo(host, *args, **kwargs)


def _local_connect(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6):
        _refuse_other_servers(address)
    return _connect(self, address)


def _local_connect_ex(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6):
        _refuse_other_servers(address)
    return _connect_ex(self, address)


socket.getaddrinfo = _local_getaddrinfo
socket.socket.connect = _local_connect
socket.socket.connect_ex = _local_connect_ex


@pytest.fixture(autouse=True)
def refused_hosts() -> Iterator[list[str]]:
    """Fail a test that wanted to reach another host, even when the code copes with the refusal."""
    _refused_hosts.clear()
    yield _refused_hosts
    assert not _refused_hosts, "the test wanted to connect to other hosts"


@pytest.fixture(autouse=True)
def _own_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.fixture(scope="session")
def docker() -> str:
    """The real docker, for the tests marked tier2_chaos."""
    if REAL_DOCKER is not None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            info = subprocess.run([REAL_DOCKER, "info"], capture_output=True, timeout=10)
            if info.returncode == 0:
                return REAL_DOCKER
    pytest.skip("needs a docker daemon")
