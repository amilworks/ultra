"""Deterministic composition of one run's tools and prompt sections.

The registry is deliberately run-local: it does not mutate process globals, and
two plugins can never claim the same tool name.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class HarnessPlugin:
    """One replaceable harness contribution with no hidden global state."""

    name: str
    order: int
    tools: tuple[Any, ...] = ()
    prompt_sections: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class HarnessSurface:
    """Frozen, deterministic model/tool surface for one agent construction."""

    tools: tuple[Any, ...]
    prompt_sections: tuple[str, ...]


class HarnessPluginRegistry:
    """Compose plugins deterministically and reject ambiguous names."""

    def __init__(self, plugins: Iterable[HarnessPlugin] = ()) -> None:
        self._plugins: dict[str, HarnessPlugin] = {}
        self._tool_owners: dict[str, str] = {}
        for plugin in plugins:
            self.register(plugin)

    def register(self, plugin: HarnessPlugin) -> None:
        if plugin.name in self._plugins:
            raise ValueError(f"duplicate harness plugin name: {plugin.name}")
        owners = dict(self._tool_owners)
        for tool in plugin.tools:
            name = str(getattr(tool, "name", "") or "").strip()
            if not name:
                continue
            if name in owners:
                raise ValueError(
                    f"duplicate tool name {name!r} in plugins {owners[name]!r} and {plugin.name!r}"
                )
            owners[name] = plugin.name
        self._plugins[plugin.name] = plugin
        self._tool_owners = owners

    def freeze(self) -> HarnessSurface:
        plugins = sorted(self._plugins.values(), key=lambda plugin: (plugin.order, plugin.name))
        return HarnessSurface(
            tools=tuple(tool for plugin in plugins for tool in plugin.tools),
            prompt_sections=tuple(
                section for plugin in plugins for section in plugin.prompt_sections
            ),
        )
