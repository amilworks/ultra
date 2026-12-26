from __future__ import annotations

import pytest
from langchain_core.tools import tool
from ultra_deepagents.harness_plugins import HarnessPlugin, HarnessPluginRegistry


@tool
def alpha_lookup(value: int) -> dict[str, int]:
    """Return a small deterministic lookup result."""
    return {"value": value}


@tool
def beta_lookup(query: str) -> dict[str, str]:
    """Return a small deterministic search result."""
    return {"query": query}


def test_plugin_surface_is_deterministic_and_cache_stable():
    plugins = [
        HarnessPlugin(
            name="alpha", order=10, tools=(alpha_lookup,), prompt_sections=("Alpha guidance.",)
        ),
        HarnessPlugin(
            name="beta", order=20, tools=(beta_lookup,), prompt_sections=("Beta guidance.",)
        ),
    ]

    forward = HarnessPluginRegistry(plugins).freeze()

    assert [tool.name for tool in forward.tools] == ["alpha_lookup", "beta_lookup"]
    assert forward.prompt_sections == ("Alpha guidance.", "Beta guidance.")
    assert HarnessPluginRegistry(reversed(plugins)).freeze() == forward


def test_plugin_registry_rejects_ambiguous_names():
    registry = HarnessPluginRegistry(
        (HarnessPlugin(name="first", order=10, tools=(alpha_lookup,)),)
    )

    with pytest.raises(ValueError, match="plugin name"):
        registry.register(HarnessPlugin(name="first", order=20, tools=(beta_lookup,)))
    with pytest.raises(ValueError, match="'alpha_lookup' in plugins 'first' and 'second'"):
        registry.register(HarnessPlugin(name="second", order=20, tools=(alpha_lookup,)))
    with pytest.raises(ValueError, match="tool name 'beta_lookup'"):
        registry.register(HarnessPlugin(name="third", order=30, tools=(beta_lookup, beta_lookup)))
