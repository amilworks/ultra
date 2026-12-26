"""Unit tests for the pyramid-conversion command builders (no engine binary needed)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from ultra_deepagents.imaging.convert import (
    ConversionDependencyError,
    ConversionInputError,
    ConversionProcessError,
    ConversionResourceError,
    PyramidSpec,
    convert_command,
)


def test_the_options_say_how_the_pyramid_is_written():
    assert PyramidSpec().options() == "compression lzw tiles 512 pyramid topdirs"
    spec = PyramidSpec(tile_size=256, compression="zip", layout="subdirs")
    assert spec.options() == "compression zip tiles 256 pyramid subdirs"


def test_convert_command_default_spec():
    assert convert_command("/data/a.czi", "/derived/a.tif", imgcnv_bin="imgcnv") == [
        "imgcnv",
        "-i",
        "/data/a.czi",
        "-o",
        "/derived/a.tif",
        "-t",
        "bigtiff",
        "-options",
        "compression lzw tiles 512 pyramid topdirs",
    ]


def test_convert_command_custom_spec():
    spec = PyramidSpec(tile_size=1024, compression="zip", layout="topdirs", fmt="bigtiff")
    cmd = convert_command("a.svs", "a.tif", spec=spec, imgcnv_bin="/usr/local/bin/imgcnv")
    assert cmd[:6] == ["/usr/local/bin/imgcnv", "-i", "a.svs", "-o", "a.tif", "-t"]
    assert cmd[6] == "bigtiff"
    assert cmd[-1] == "compression zip tiles 1024 pyramid topdirs"


def test_derive_pyramid_creates_destination_directory(tmp_path):
    # imgcnv won't mkdir the output dir; derive_pyramid must, or it fails with
    # "Cannot write into" on a fresh derived/ (regression: first-upload in a clean
    # docker volume). Use `true` as a stand-in engine so no native lib is needed.
    src = tmp_path / "src.tif"
    src.write_bytes(b"x")
    dst = tmp_path / "derived" / "out.tif"
    from ultra_deepagents.imaging.convert import derive_pyramid

    result = derive_pyramid(str(src), str(dst), imgcnv_bin="true")
    assert result.ok
    assert dst.parent.is_dir()


def test_derive_pyramid_classifies_missing_dependency(tmp_path):
    from ultra_deepagents.imaging.convert import derive_pyramid

    with pytest.raises(ConversionDependencyError):
        derive_pyramid("source.tif", tmp_path / "out.tif", imgcnv_bin="definitely-not-imgcnv")


def test_derive_pyramid_classifies_killed_process_as_resource_failure(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from ultra_deepagents.imaging import convert

    monkeypatch.setattr(
        convert.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=137,
            stdout="",
            stderr="killed",
        ),
    )
    with pytest.raises(ConversionResourceError):
        convert.derive_pyramid("source.tif", tmp_path / "out.tif")


def test_derive_pyramid_refuses_an_unsupported_input_and_logs_what_imgcnv_said(tmp_path, caplog):
    from ultra_deepagents.imaging import convert

    imgcnv = tmp_path / "imgcnv"
    imgcnv.write_text(
        "#!/bin/sh\n"
        "echo Input format is not supported\n"
        "head -c 10000 /dev/zero | tr '\\0' x >&2\n"
        "printf '\\377 is not a TIFF' >&2\n"
        "exit 1\n"
    )
    imgcnv.chmod(0o755)

    with pytest.raises(ConversionInputError):
        convert.derive_pyramid("source.invalid", tmp_path / "out.tif", imgcnv_bin=str(imgcnv))

    (message,) = caplog.messages
    assert message.startswith("imgcnv failed (exit status 1): x")
    assert message.endswith("\ufffd is not a TIFF")
    assert len(message) < 2200


def test_derive_pyramid_keeps_unknown_nonzero_diagnostic_retryable(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from ultra_deepagents.imaging import convert

    monkeypatch.setattr(
        convert.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="unsupported codec handshake failed",
        ),
    )

    with pytest.raises(ConversionProcessError):
        convert.derive_pyramid("source.tif", tmp_path / "out.tif")


@pytest.mark.parametrize(
    "option",
    [
        {"tile_size": 0},
        {"tile_size": -512},
        {"tile_size": "512"},
        {"tile_size": True},
        {"compression": "bogus"},
        {"layout": "sideways"},
        {"fmt": "gif"},
    ],
    ids=str,
)
def test_a_spec_with_an_unknown_option_is_refused(option):
    with pytest.raises(ValueError):
        PyramidSpec(**option)
