"""What the tests of the image engines share: a stand-in for the native library, and the steps
that the service does around an engine."""

from __future__ import annotations

import asyncio
import sys
import types

from ultra_deepagents.imaging.atlas import assemble_atlas, assemble_scalar_volume
from ultra_deepagents.imaging.engine_api import View
from ultra_deepagents.imaging.pool import InlineRunner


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


def draw_atlas(engine, path, view=None):
    """The atlas as PNG."""
    return asyncio.run(assemble_atlas(InlineRunner(engine=engine), path, view or View()))


def read_volume(engine, path, *, channel=0, t=0, sampling="box"):
    plan = engine.scalar_plan(path, channel=channel, t=t, sampling=sampling)
    return asyncio.run(assemble_scalar_volume(InlineRunner(engine=engine), path, plan))
