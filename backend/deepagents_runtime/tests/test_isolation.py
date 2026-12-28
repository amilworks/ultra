"""What conftest.py promises to every test."""

from __future__ import annotations

import socket
import subprocess
from pathlib import Path

import pytest


def test_docker_is_a_stand_in_without_a_daemon():
    result = subprocess.run(["docker", "info"], capture_output=True, text=True)

    assert result.returncode == 1
    assert "stand-in" in result.stderr


def test_relative_paths_lead_to_the_tests_own_folder(tmp_path: Path):
    Path("data/artifacts").mkdir(parents=True)

    assert (tmp_path / "data/artifacts").is_dir()


def test_other_hosts_are_refused_and_remembered(refused_hosts: list[str]):
    with pytest.raises(OSError, match=r"do not connect to example.com"):
        socket.create_connection(("example.com", 80))
    with (
        socket.socket() as connection,
        pytest.raises(OSError, match=r"do not connect to 192.0.2.1"),
    ):
        connection.connect(("192.0.2.1", 80))

    assert refused_hosts == ["example.com", "192.0.2.1"]
    refused_hosts.clear()


def test_this_machine_is_not_another_host():
    with socket.create_server(("127.0.0.1", 0)) as server:
        for name in ("127.0.0.1", "localhost", b"localhost"):
            address = socket.getaddrinfo(name, server.getsockname()[1], socket.AF_INET)[0][4]
            socket.create_connection(address).close()


def test_the_app_that_runs_on_this_machine_is_refused():
    for port in (4222, 8000):  # its queue and its control plane
        with pytest.raises(ConnectionRefusedError, match="have not started this server"):
            socket.create_connection(("127.0.0.1", port))


def test_a_server_that_is_away_has_a_reserved_name():
    with pytest.raises(OSError, match=r"do not connect to control.test"):
        socket.create_connection(("control.test", 80))
