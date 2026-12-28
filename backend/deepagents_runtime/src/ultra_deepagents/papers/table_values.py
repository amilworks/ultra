"""Single values of a table from a paper: what a reader may have written, and what it means."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any, NoReturn, cast

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RUNTIME_IDENTITY_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_QWEN_MODEL_RE = re.compile(r"(?:^|[/_.:-])qwen(?:$|[0-9/_.:-])", re.IGNORECASE)
_MUTABLE_REVISIONS = {"default", "head", "latest", "main", "master", "unknown", "unspecified"}
_UNBOUND_UNITS = {"n/a", "na", "none", "unknown", "unspecified"}
_NUMERIC_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(?P<number>[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?)"
    r"(?![A-Za-z0-9_.])"
)
_NONEXACT_NUMERIC_MARKERS = frozenset("<>≤≥~≈≃∼±")
_NONEXACT_NUMERIC_QUALIFIER_RE = re.compile(
    r"(?:"
    r"\+/-|\bplus(?:\s+or)?\s+minus\b|"
    r"\b(?:about|approximately|around|circa|roughly|near|nearly|between|"
    r"less\s+than|greater\s+than|at\s+least|at\s+most|more\s+than|"
    r"no\s+more\s+than|no\s+less\s+than|up\s+to|below|above|under|over)\b|"
    r"\bapprox\.?|\bca\."
    r")",
    re.IGNORECASE,
)


class PaperTableEvidenceValidationError(ValueError):
    """Stable, machine-classifiable paper-table evidence failure."""

    def __init__(self, code: str, path: str, message: str) -> None:
        self.code = code
        self.path = path
        self.message = message
        super().__init__(f"{code} at {path}: {message}")


def _fail(code: str, path: str, message: str) -> NoReturn:
    raise PaperTableEvidenceValidationError(code, path, message)


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail("invalid_object", path, "expected an object")
    return cast(Mapping[str, Any], value)


def _sequence(value: Any, path: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        _fail("invalid_array", path, "expected an array")
    return cast(Sequence[Any], value)


def _require_exact_keys(
    value: Mapping[str, Any],
    path: str,
    *,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    optional = optional or set()
    keys = set(value)
    if any(not isinstance(key, str) for key in value):
        _fail("invalid_key", path, "object keys must be strings")
    missing = sorted(required - keys)
    extra = sorted(keys - required - optional)
    if "uncertainty" in extra:
        _fail(
            "unsupported_uncertainty",
            f"{path}.uncertainty",
            "the schema cannot represent a structured uncertainty without observed provenance",
        )
    if missing:
        _fail("missing_keys", path, f"missing required keys: {', '.join(missing)}")
    if extra:
        _fail("unexpected_keys", path, f"unexpected keys: {', '.join(extra)}")


def _sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        _fail("invalid_sha256", path, "expected 64 lowercase hexadecimal characters")
    return cast(str, value)


def _runtime_identity(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _RUNTIME_IDENTITY_RE.fullmatch(value):
        _fail("invalid_runtime_identity", path, "expected immutable sha256:<64 lowercase hex>")
    return cast(str, value)


def _positive_int(value: Any, path: str, *, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > maximum:
        _fail("invalid_integer", path, f"expected an integer in [1, {maximum}]")
    return cast(int, value)


def _nonnegative_int(value: Any, path: str, *, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > maximum:
        _fail("invalid_integer", path, f"expected an integer in [0, {maximum}]")
    return cast(int, value)


def _finite_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail("invalid_number", path, "expected a JSON number")
    number = float(value)
    if not math.isfinite(number):
        _fail("nonfinite_number", path, "NaN and infinity are forbidden")
    return number


def _identifier(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value):
        _fail("invalid_identifier", path, "expected a stable ASCII identifier")
    return cast(str, value)


def _text(value: Any, path: str, *, maximum: int) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail("invalid_text", path, "expected non-empty text")
    if len(value) > maximum:
        _fail("invalid_text", path, f"text exceeds {maximum} characters")
    for character in value:
        if ord(character) < 32 and character not in {"\t", "\n", "\r"}:
            _fail("invalid_text", path, "text contains a forbidden control character")
    return value


def _optional_text(value: Any, path: str, *, maximum: int) -> str | None:
    if value is None:
        return None
    return _text(value, path, maximum=maximum)


def _unit(value: Any, path: str) -> str | None:
    if value is None:
        return None
    unit = _text(value, path, maximum=64)
    if unit != unit.strip():
        _fail("invalid_unit", path, "unit must not contain leading or trailing whitespace")
    if unit.casefold() in _UNBOUND_UNITS:
        _fail("invalid_unit", path, "unknown units must be null, not a placeholder string")
    return unit


def _qwen_model(value: Any, path: str) -> str:
    model_id = _text(value, path, maximum=256)
    if _QWEN_MODEL_RE.search(model_id) is None:
        _fail("non_qwen_model", path, "model ID must identify a Qwen model")
    return model_id


def _immutable_revision(value: Any, path: str) -> str:
    revision = _text(value, path, maximum=256)
    if revision.casefold() in _MUTABLE_REVISIONS:
        _fail("mutable_revision", path, "revision must be immutable, not an alias")
    return revision


def _normalized_comparison_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def parse_exact_numeric_literal(value: str, path: str = "$.text") -> Decimal:
    """Return one exact numeric literal or fail on ambiguity/nonexact qualifiers."""

    normalized = _normalized_comparison_text(value).replace("−", "-")
    if any(marker in normalized for marker in _NONEXACT_NUMERIC_MARKERS) or (
        _NONEXACT_NUMERIC_QUALIFIER_RE.search(normalized) is not None
    ):
        _fail(
            "nonliteral_numeric_text",
            path,
            "inequality, approximation, and plus/minus text cannot expose an exact numeric value",
        )
    matches = list(_NUMERIC_LITERAL_RE.finditer(normalized))
    if not matches:
        _fail(
            "numeric_text_unparseable",
            path,
            "numeric_value requires one decimal or scientific-notation literal in text",
        )
    if len(matches) != 1:
        _fail(
            "ambiguous_numeric_text",
            path,
            "numeric_value requires exactly one numeric literal in text",
        )
    literal = matches[0].group("number").replace(",", "")
    try:
        parsed = Decimal(literal)
    except InvalidOperation:
        _fail("numeric_text_unparseable", path, "numeric text literal is invalid")
    if not parsed.is_finite():
        _fail("numeric_text_unparseable", path, "numeric text literal must be finite")
    return parsed


def _numeric_literal_from_observed_text(value: str, path: str) -> Decimal:
    return parse_exact_numeric_literal(value, path)
