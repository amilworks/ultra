"""Unit tests for the bioio transcode (no bioio/native engine needed)."""

from __future__ import annotations

import builtins
import os
import sys
from types import ModuleType, SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
from ultra_deepagents.imaging.transcode import (
    TranscodeDependencyError,
    TranscodedScene,
    TranscodeError,
    TranscodeOperationalError,
    TranscodeResourceError,
    transcode_to_ome_tiff,
)


def test_transcode_raises_when_bioio_missing(monkeypatch, tmp_path):
    # Missing runtime dependencies are operational and retryable; they must not
    # manufacture a permanent unsupported-source marker for a valid image.
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "bioio" or name.startswith("bioio."):
            raise ImportError("bioio not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(TranscodeDependencyError):
        transcode_to_ome_tiff(str(tmp_path / "x.lif"), str(tmp_path / "out.ome.tif"))


def _install_fake_bioio(monkeypatch, bio_image):
    bioio_module = ModuleType("bioio")
    bioio_module.BioImage = bio_image
    tifffile_module = ModuleType("tifffile")
    tifffile_module.imwrite = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, "bioio", bioio_module)
    monkeypatch.setitem(sys.modules, "tifffile", tifffile_module)


def test_the_first_scene_is_written_with_its_channels_and_spacing(monkeypatch, tmp_path):
    pixels = {"Overview": (1, 2, 3, 4, 5), "Mosaic": (1, 1, 1, 400, 500)}

    class TwoScenes:
        scenes = tuple(pixels)
        channel_names = ["DAPI", "FITC"]
        physical_pixel_sizes = SimpleNamespace(Z=1.5, Y=None, X=0.25)

        def set_scene(self, index):
            self.current_scene = self.scenes[index]

        def get_image_data(self, dims):
            assert dims == "TCZYX"
            return np.zeros(pixels[self.current_scene], np.uint16)

    _install_fake_bioio(monkeypatch, lambda _path: TwoScenes())
    written = []
    monkeypatch.setattr(
        sys.modules["tifffile"], "imwrite", lambda *args, **options: written.append((args, options))
    )

    scene = transcode_to_ome_tiff("two.lif", "out.ome.tif")

    assert scene == TranscodedScene(series_count=2, series_index=0, series_name="Overview")
    [((destination, data), options)] = written
    assert destination == "out.ome.tif" and data.shape == pixels["Overview"]
    assert options == {
        "ome": True,
        "bigtiff": True,
        "metadata": {
            "axes": "TCZYX",
            "PhysicalSizeX": 0.25,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeZ": 1.5,
            "PhysicalSizeZUnit": "µm",
            "Channel": {"Name": ["DAPI", "FITC"]},
        },
    }


def test_structured_transcode_failures_share_the_base_contract():
    assert issubclass(TranscodeDependencyError, TranscodeError)
    assert issubclass(TranscodeOperationalError, TranscodeError)
    assert issubclass(TranscodeResourceError, TranscodeError)


def test_bioio_unsupported_format_exception_is_retryable_plugin_ambiguity(monkeypatch, tmp_path):
    exceptions_module = ModuleType("bioio_base.exceptions")

    class UnsupportedFileFormatError(Exception):
        pass

    exceptions_module.UnsupportedFileFormatError = UnsupportedFileFormatError
    bioio_base_module = ModuleType("bioio_base")
    bioio_base_module.exceptions = exceptions_module
    monkeypatch.setitem(sys.modules, "bioio_base", bioio_base_module)
    monkeypatch.setitem(sys.modules, "bioio_base.exceptions", exceptions_module)
    _install_fake_bioio(
        monkeypatch,
        lambda _path: (_ for _ in ()).throw(UnsupportedFileFormatError("plugin not installed")),
    )

    with pytest.raises(TranscodeDependencyError):
        transcode_to_ome_tiff(str(tmp_path / "source.czi"), str(tmp_path / "out.ome.tif"))


def test_generic_bioio_constructor_failure_is_retryable_operational(monkeypatch, tmp_path):
    _install_fake_bioio(
        monkeypatch,
        lambda _path: (_ for _ in ()).throw(RuntimeError("opaque reader failure")),
    )

    with pytest.raises(TranscodeOperationalError):
        transcode_to_ome_tiff(str(tmp_path / "source.czi"), str(tmp_path / "out.ome.tif"))


def test_empty_decoded_array_is_explicit_deterministic_input_failure(monkeypatch, tmp_path):
    class EmptyImage:
        scenes = ["Scene:0"]
        current_scene = "Scene:0"

        def set_scene(self, _index):
            return None

        def get_image_data(self, _dims):
            return SimpleNamespace(size=0)

    _install_fake_bioio(monkeypatch, lambda _path: EmptyImage())

    with pytest.raises(TranscodeError) as excinfo:
        transcode_to_ome_tiff(str(tmp_path / "source.czi"), str(tmp_path / "out.ome.tif"))

    assert excinfo.value.__class__.__name__ == "TranscodeInputError"
