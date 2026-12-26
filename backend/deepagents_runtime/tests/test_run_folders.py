"""The worker and the code of a run use the same folders at the same time."""

from __future__ import annotations

import contextlib
import os
import shutil
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from ultra_deepagents.run_folders import PRIVATE_FOLDER, Found, RunFolder, private_run_folder


@pytest.fixture
def run(tmp_path: Path) -> RunFolder:
    (tmp_path / "runs/run-1").mkdir(parents=True)
    _file(tmp_path / "elsewhere/data/a.txt", "not for this run")
    return RunFolder(tmp_path / "runs/run-1")


@pytest.fixture(autouse=True)
def nothing_else_changes(run: RunFolder, tmp_path: Path):
    descriptors = len(os.listdir("/dev/fd"))
    yield
    assert (tmp_path / "elsewhere/data/a.txt").read_text() == "not for this run"
    assert os.listdir(tmp_path / "elsewhere/data") == ["a.txt"]
    private = tmp_path / "runs" / PRIVATE_FOLDER
    assert not private.exists() or not os.listdir(private)
    assert len(os.listdir("/dev/fd")) == descriptors


def _file(path: Path, text: str = "text") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _elsewhere(path: Path) -> Path:
    return next(above for above in path.parents if above.name == "runs").with_name("elsewhere")


def _link_to_the_file(path: Path) -> None:
    path.symlink_to(_elsewhere(path) / "data/a.txt")


def _link_to_the_folder(path: Path) -> None:
    path.symlink_to(_elsewhere(path) / "data")


def _link_to_nothing(path: Path) -> None:
    path.symlink_to(path)


def _full_folder(path: Path) -> None:
    _file(path / "deep/b.txt")


IN_PLACE_OF_A_FILE = [
    _link_to_the_file,
    _link_to_the_folder,
    _link_to_nothing,
    os.mkfifo,
    _full_folder,
]


def test_a_file_is_opened(run: RunFolder) -> None:
    _file(run.path / "plots/a.txt", "line one")

    for name in ("plots/a.txt", "./plots//a.txt"):
        with run.open(name) as stream:
            assert stream.read() == b"line one"


@pytest.mark.parametrize("make", [None, *IN_PLACE_OF_A_FILE])
def test_nothing_but_a_file_is_opened(
    run: RunFolder, tmp_path: Path, make: Callable[[Path], None] | None
) -> None:
    (run.path / "plots").mkdir()
    if make:
        make(run.path / "plots/a.txt")

    with pytest.raises(OSError, match=r"plots/a\.txt") as refused:
        run.open("plots/a.txt")
    assert str(tmp_path) not in str(refused.value)


def test_no_folder_on_the_way_is_a_link(run: RunFolder, tmp_path: Path) -> None:
    (run.path / "plots").symlink_to(tmp_path / "elsewhere")

    with pytest.raises(OSError):
        run.open("plots/data/a.txt")
    with pytest.raises(OSError):
        run.write("plots/data/a.txt", b"new")
    with pytest.raises(OSError):
        run.write_once("plots/data/b.txt", b"new")
    assert run.scan("plots/data") == run.scan("plots") == Found([], [])


@pytest.mark.parametrize("name", ["", ".", "..", "plots/..", "../run-1/a.txt", "/etc/hosts"])
def test_a_name_stays_below_the_folder(run: RunFolder, name: str) -> None:
    for use in (run.open, lambda name: run.write(name, b"new")):
        with pytest.raises(ValueError, match="not a name"):
            use(name)


def test_a_scan_tells_files_from_the_rest(run: RunFolder) -> None:
    for name in ("a-b/1.txt", "a/2.txt", "a/deep/3.txt", "a.txt", ".cache/4.txt"):
        _file(run.path / name)
    os.mkfifo(run.path / "a/pipe")
    _link_to_the_file(run.path / "a/link.txt")
    _link_to_the_folder(run.path / "a/deep/linked")

    assert run.scan() == Found(["a.txt"], [])
    assert run.scan("a") == Found(["a/2.txt"], ["a/link.txt", "a/pipe"])
    assert run.scan("a/deep") == Found(["a/deep/3.txt"], ["a/deep/linked"])
    assert run.scan(recursive=True, enter=lambda name: name != ".cache") == Found(
        ["a/2.txt", "a/deep/3.txt", "a-b/1.txt", "a.txt"],
        ["a/deep/linked", "a/link.txt", "a/pipe"],
    )
    assert run.scan("a/2.txt") == run.scan("missing") == Found([], [])


def test_a_scan_names_the_folders_it_could_not_read(run: RunFolder) -> None:
    deep = "/".join(["d"] * 80)
    _file(run.path / deep / "a.txt")
    _file(run.path / "closed/a.txt")
    (run.path / "closed").chmod(0)
    try:
        found = run.scan(recursive=True)
    finally:
        (run.path / "closed").chmod(0o700)

    may_read_everything = os.geteuid() == 0
    assert found.files == (["closed/a.txt"] if may_read_everything else [])
    assert found.others == ([] if may_read_everything else ["closed"]) + ["/".join(["d"] * 65)]


def test_a_scan_sets_apart_a_name_that_is_no_text(run: RunFolder, monkeypatch) -> None:
    class Entry:  # not every file system accepts such a file
        name = os.fsdecode(b"caf\xe9.txt")

        def is_dir(self, *, follow_symlinks: bool) -> bool:
            return False

        def is_file(self, *, follow_symlinks: bool) -> bool:
            return True

    monkeypatch.setattr(os, "scandir", lambda _folder: contextlib.nullcontext([Entry()]))
    found = run.scan()
    monkeypatch.undo()

    assert found == Found([], [Entry.name])


@pytest.mark.parametrize("in_the_way", [None, _file, *IN_PLACE_OF_A_FILE])
@pytest.mark.parametrize("kind", ["file", "folder"])
def test_what_has_the_name_is_replaced(
    run: RunFolder, in_the_way: Callable[[Path], None] | None, kind: str
) -> None:
    place = run.path / "staged/a.txt"
    if in_the_way:
        place.parent.mkdir()
        in_the_way(place)

    with run.private() as private:
        new = private / "new" if kind == "file" else private / "new/a.txt"
        _file(new, "new")
        assert run.put(private / "new", "staged/a.txt") == place

    assert not place.is_symlink()
    assert (place if kind == "file" else place / "a.txt").read_text() == "new"
    assert os.listdir(place.parent) == ["a.txt"]


def test_a_write_that_fails_leaves_the_old_file(run: RunFolder, monkeypatch) -> None:
    _file(run.path / "a.txt", "old")

    def full(path: Path, data: bytes) -> None:
        path.open("wb").write(data[:1])
        raise OSError(28, "No space left on device", str(path))

    monkeypatch.setattr(Path, "write_bytes", full)
    with pytest.raises(OSError, match=r"No space left on device: 'a\.txt'"):
        run.write("a.txt", b"new")

    assert (run.path / "a.txt").read_text() == "old"


def test_calls_at_the_same_time_leave_one_whole_result(run: RunFolder) -> None:
    failures: list[BaseException] = []

    def replace(number: int) -> None:
        try:
            for _ in range(20):
                with run.private() as private:
                    for part in range(3):
                        _file(private / "new" / f"{part}.txt", str(number))
                    run.put(private / "new", "staged/data")
        except BaseException as failure:
            failures.append(failure)

    threads = [threading.Thread(target=replace, args=(number,)) for number in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not failures
    parts = {path.name: path.read_text() for path in (run.path / "staged/data").iterdir()}
    assert sorted(parts) == ["0.txt", "1.txt", "2.txt"]
    assert len(set(parts.values())) == 1


def test_the_private_folder_of_a_run_is_beside_its_workspace(run: RunFolder) -> None:
    folder = private_run_folder(run.path)
    try:
        assert folder == private_run_folder(str(run.path))
        assert folder.is_dir()
        assert not folder.is_relative_to(run.path)
        assert folder.parent.stat().st_mode & 0o777 == 0o700
    finally:
        shutil.rmtree(folder)
