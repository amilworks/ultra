"""Cuts the input and the output of a tool down to what an event may carry."""

from __future__ import annotations

from typing import Any

from ultra_deepagents.run.messages import text_of

_MAX_DEPTH = 8
_MAX_NODES = 256
_MAX_ITEMS = 20


def compact_mapping(
    value: dict[str, Any],
    *,
    _depth: int = 0,
    _seen: set[int] | None = None,
    _budget: dict[str, int] | None = None,
) -> dict[str, Any]:
    seen = _seen if _seen is not None else set()
    budget = _budget if _budget is not None else {"nodes": _MAX_NODES}
    if _depth >= _MAX_DEPTH:
        return {"_truncated": "depth_limit"}
    identity = id(value)
    if identity in seen:
        return {"_truncated": "cycle"}
    seen.add(identity)
    compact: dict[str, Any] = {}
    try:
        for index, (key, item) in enumerate(value.items()):
            if index >= _MAX_ITEMS or budget["nodes"] <= 0:
                compact["_truncated"] = "item_or_node_limit"
                break
            compact[str(key)[:128]] = compact_value(
                item,
                _depth=_depth + 1,
                _seen=seen,
                _budget=budget,
            )
    finally:
        seen.discard(identity)
    return compact


def compact_value(
    value: Any,
    *,
    max_chars: int = 2000,
    _depth: int = 0,
    _seen: set[int] | None = None,
    _budget: dict[str, int] | None = None,
) -> Any:
    seen = _seen if _seen is not None else set()
    budget = _budget if _budget is not None else {"nodes": _MAX_NODES}
    if budget["nodes"] <= 0:
        return "[truncated: node limit]"
    budget["nodes"] -= 1
    if _depth >= _MAX_DEPTH:
        return "[truncated: depth limit]"
    if isinstance(value, dict):
        return compact_mapping(
            value,
            _depth=_depth,
            _seen=seen,
            _budget=budget,
        )
    if isinstance(value, list | tuple):
        identity = id(value)
        if identity in seen:
            return "[truncated: cycle]"
        seen.add(identity)
        try:
            compact = [
                compact_value(
                    item,
                    max_chars=max_chars,
                    _depth=_depth + 1,
                    _seen=seen,
                    _budget=budget,
                )
                for item in value[:_MAX_ITEMS]
                if budget["nodes"] > 0
            ]
        finally:
            seen.discard(identity)
        if len(value) > _MAX_ITEMS:
            compact.append("[truncated: item limit]")
        return compact
    if isinstance(value, str):
        return value if len(value) <= max_chars else f"{value[:max_chars]}... [truncated]"
    if isinstance(value, int | float | bool) or value is None:
        return value
    return shortened(value, max_chars=max_chars)


def shortened(value: Any, *, max_chars: int = 2000) -> str:
    text = text_of(value) or str(value)
    return text if len(text) <= max_chars else f"{text[:max_chars]}... [truncated]"


def without_empty(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if value is not None and value != ""}
