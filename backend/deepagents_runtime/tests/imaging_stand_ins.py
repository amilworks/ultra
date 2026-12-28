"""Stand-in for the native image library, so that the engine on top of it can be tested."""

from __future__ import annotations

import sys
import types


def native_library(monkeypatch, *, meta, read):
    """Let ``meta(path)`` and ``read(path, pipeline)`` answer for ``libbioimage``. Returns the
    list of the pipelines it is asked for."""
    pipelines = []

    def recorded_read(path, pipeline, _cache):
        pipelines.append(pipeline)
        return read(path, pipeline)

    binding = types.ModuleType("libbioimage.libbioimage")
    binding.Cache = lambda size: None
    binding.meta = lambda path, _cache: meta(path)
    binding.read = recorded_read
    package = types.ModuleType("libbioimage")
    package.libbioimage = binding
    monkeypatch.setitem(sys.modules, "libbioimage", package)
    monkeypatch.setitem(sys.modules, "libbioimage.libbioimage", binding)
    return pipelines
