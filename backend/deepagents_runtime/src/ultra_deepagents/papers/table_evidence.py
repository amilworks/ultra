"""Fail-closed evidence envelope for tables observed in rendered paper pages.

``ultra.paper-table-evidence.v2`` binds a rectangular table transcription to the
exact PDF, rendered page, observation-region, model-input, independently pinned
deployment attestation, endpoint-reported model identity, and raw model response.
It records a closed scientific extraction specification, cell-level visual
locations, and optional born-digital text comparisons, then seals the normalized
envelope with a canonical SHA-256.

This module is validation only.  It does not render PDFs, invoke Qwen, perform OCR,
verify that declared hashes correspond to bytes held elsewhere, or enforce
prompt-injection isolation. It does require every exposed numeric value to equal
the one unambiguous finite decimal/scientific literal in its observed cell text;
that consistency check does not prove that the visual transcription itself is true.
The required prompt-injection metadata is deliberately labelled ``metadata_only``:
the caller must enforce the data/instruction boundary in its prompt and inference
runtime.

The cell schema intentionally has no structured uncertainty field.  Literal
uncertainty text can be retained in ``text``, but an uncertainty value cannot be
added unless a future schema defines how it is observed and provenance-bound.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ultra_deepagents.papers.table_geometry import _validate_cell_geometry
from ultra_deepagents.papers.table_parts import (
    ExtractionSpecBinding,
    ObservationStatus,
    PixelBBox,
    QwenInferenceBinding,
    SourceBinding,
    TableGrid,
    _parse_inference,
    _parse_prompt_injection_neutrality,
    _parse_source,
    _parse_table,
    parse_extraction_spec,
)
from ultra_deepagents.papers.table_values import (
    _fail,
    _identifier,
    _immutable_revision,
    _mapping,
    _nonnegative_int,
    _normalized_comparison_text,
    _optional_text,
    _positive_int,
    _qwen_model,
    _require_exact_keys,
    _runtime_identity,
    _sequence,
    _sha256,
    _text,
)

PAPER_TABLE_EVIDENCE_SCHEMA = "ultra.paper-table-evidence.v2"
DEPLOYMENT_ATTESTATION_SCHEMA = "ultra.qwen-vlm-deployment-attestation.v1"
CANONICAL_JSON_PROFILE = "ultra.canonical-json.v1"


@dataclass(frozen=True, slots=True)
class BornDigitalCellCheck:
    row_id: str
    column_id: str
    text: str
    text_sha256: str
    start_char: int | None = None
    end_char: int | None = None

    @property
    def coordinate(self) -> tuple[str, str]:
        return (self.row_id, self.column_id)

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "row_id": self.row_id,
            "column_id": self.column_id,
            "text": self.text,
            "text_sha256": self.text_sha256,
        }
        if self.start_char is not None and self.end_char is not None:
            result["start_char"] = self.start_char
            result["end_char"] = self.end_char
        return result


@dataclass(frozen=True, slots=True)
class BornDigitalCrossCheck:
    extractor_id: str
    extractor_revision: str
    page_text_sha256: str
    cells: tuple[BornDigitalCellCheck, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "extractor_id": self.extractor_id,
            "extractor_revision": self.extractor_revision,
            "page_text_sha256": self.page_text_sha256,
            "cells": [cell.as_dict() for cell in self.cells],
        }


def _validate_extraction_semantics(
    spec: ExtractionSpecBinding,
    *,
    source: SourceBinding,
    inference: QwenInferenceBinding,
    table: TableGrid,
) -> None:
    if spec.page != source.page:
        _fail(
            "extraction_page_mismatch",
            "$.extraction_spec.page",
            "requested page must equal the provenance-bound rendered page",
        )
    if spec.table_id != table.table_id:
        _fail(
            "extraction_table_id_mismatch",
            "$.table.table_id",
            "model output table ID must equal the requested stable table ID",
        )
    if not (spec.row_bounds.minimum <= len(table.rows) <= spec.row_bounds.maximum):
        _fail("row_count_out_of_bounds", "$.table.rows", "model row count violates request bounds")
    if not (spec.column_bounds.minimum <= len(table.columns) <= spec.column_bounds.maximum):
        _fail(
            "column_count_out_of_bounds",
            "$.table.columns",
            "model column count violates request bounds",
        )
    if spec.expected_rows:
        observed_rows = tuple((row.row_id, row.label) for row in table.rows)
        expected_rows = tuple((row.row_id, row.label) for row in spec.expected_rows)
        if observed_rows != expected_rows:
            _fail(
                "expected_row_identity_mismatch",
                "$.table.rows",
                "model row IDs/labels do not exactly match the closed extraction request",
            )
    if spec.expected_columns:
        observed_columns = tuple(
            (column.column_id, column.label, column.unit) for column in table.columns
        )
        expected_columns = tuple(
            (column.column_id, column.label, column.unit) for column in spec.expected_columns
        )
        if observed_columns != expected_columns:
            _fail(
                "expected_column_identity_mismatch",
                "$.table.columns",
                "model header IDs/labels/units do not exactly match the closed extraction request",
            )
    requested_region = spec.source_region_px or PixelBBox(
        x0=0.0,
        y0=0.0,
        x1=float(source.render.width_px),
        y1=float(source.render.height_px),
    )
    if source.region.bbox_px != requested_region:
        _fail(
            "observation_region_mismatch",
            "$.source.region.bbox_px",
            "observation region must exactly equal the requested full-page region or crop",
        )
    if (
        inference.model_input_width_px > source.region.width_px
        or inference.model_input_height_px > source.region.height_px
    ):
        _fail(
            "model_input_upsampled",
            "$.inference",
            "durable table evidence forbids unqualified model-input upsampling",
        )
    source_aspect = source.region.width_px / source.region.height_px
    model_aspect = inference.model_input_width_px / inference.model_input_height_px
    if not math.isclose(source_aspect, model_aspect, rel_tol=0.01, abs_tol=0.01):
        _fail(
            "model_input_aspect_mismatch",
            "$.inference",
            "model input must preserve the exact observation region aspect ratio",
        )


def _parse_born_digital_cross_check(
    value: Any,
    *,
    table: TableGrid,
) -> BornDigitalCrossCheck:
    cross_check = _mapping(value, "$.born_digital_cross_check")
    _require_exact_keys(
        cross_check,
        "$.born_digital_cross_check",
        required={"extractor_id", "extractor_revision", "page_text_sha256", "cells"},
    )
    coordinates = {cell.coordinate for cell in table.cells}
    row_order = {row.row_id: index for index, row in enumerate(table.rows)}
    column_order = {column.column_id: index for index, column in enumerate(table.columns)}
    raw_cells = _sequence(cross_check["cells"], "$.born_digital_cross_check.cells")
    checks: dict[tuple[str, str], BornDigitalCellCheck] = {}
    for index, raw_check in enumerate(raw_cells):
        path = f"$.born_digital_cross_check.cells[{index}]"
        check = _mapping(raw_check, path)
        _require_exact_keys(
            check,
            path,
            required={"row_id", "column_id", "text", "text_sha256"},
            optional={"start_char", "end_char"},
        )
        row_id = _identifier(check["row_id"], f"{path}.row_id")
        column_id = _identifier(check["column_id"], f"{path}.column_id")
        coordinate = (row_id, column_id)
        if coordinate not in coordinates:
            _fail("unknown_cross_check_cell", path, f"unknown cell coordinate {coordinate!r}")
        if coordinate in checks:
            _fail("duplicate_cross_check_cell", path, f"duplicate coordinate {coordinate!r}")
        text_value = _text(check["text"], f"{path}.text", maximum=4096)
        text_sha256 = _sha256(check["text_sha256"], f"{path}.text_sha256")
        observed_digest = hashlib.sha256(text_value.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(text_sha256, observed_digest):
            _fail(
                "cross_check_text_sha256_mismatch",
                f"{path}.text_sha256",
                "digest does not match the exact UTF-8 born-digital cell text",
            )
        has_start = "start_char" in check
        has_end = "end_char" in check
        if has_start != has_end:
            _fail(
                "cross_check_span_incomplete",
                path,
                "start_char and end_char must either both be present or both be omitted",
            )
        start_char: int | None = None
        end_char: int | None = None
        if has_start and has_end:
            start_char = _nonnegative_int(
                check["start_char"],
                f"{path}.start_char",
                maximum=100_000_000,
            )
            end_char = _positive_int(
                check["end_char"],
                f"{path}.end_char",
                maximum=100_000_000,
            )
            if end_char <= start_char or end_char - start_char != len(text_value):
                _fail(
                    "cross_check_span_text_mismatch",
                    path,
                    "the exclusive character span length must equal the exact cell text length",
                )
        checks[coordinate] = BornDigitalCellCheck(
            row_id=row_id,
            column_id=column_id,
            text=text_value,
            text_sha256=text_sha256,
            start_char=start_char,
            end_char=end_char,
        )
    ordered = tuple(
        checks[coordinate]
        for coordinate in sorted(
            checks,
            key=lambda item: (row_order[item[0]], column_order[item[1]]),
        )
    )
    return BornDigitalCrossCheck(
        extractor_id=_text(
            cross_check["extractor_id"],
            "$.born_digital_cross_check.extractor_id",
            maximum=256,
        ),
        extractor_revision=_immutable_revision(
            cross_check["extractor_revision"],
            "$.born_digital_cross_check.extractor_revision",
        ),
        page_text_sha256=_sha256(
            cross_check["page_text_sha256"],
            "$.born_digital_cross_check.page_text_sha256",
        ),
        cells=ordered,
    )


def _validate_cross_check_semantics(
    table: TableGrid,
    cross_check: BornDigitalCrossCheck | None,
) -> None:
    checks = {} if cross_check is None else {cell.coordinate: cell for cell in cross_check.cells}
    for cell in table.cells:
        path = f"$.table.cells[{cell.row_id!r},{cell.column_id!r}]"
        check = checks.get(cell.coordinate)
        if cell.observation_status is ObservationStatus.CROSS_CHECKED:
            if check is None:
                _fail("cross_check_missing", path, "cross_checked requires born-digital cell text")
            assert cell.text is not None
            if _normalized_comparison_text(cell.text) != _normalized_comparison_text(check.text):
                _fail(
                    "cross_check_disagrees",
                    path,
                    "cross_checked text must match born-digital text after NFKC/whitespace normalization",
                )
        elif cell.observation_status is ObservationStatus.CONFLICT:
            if check is None:
                _fail("conflict_evidence_missing", path, "conflict requires born-digital cell text")
            assert cell.text is not None
            if _normalized_comparison_text(cell.text) == _normalized_comparison_text(check.text):
                _fail(
                    "false_conflict",
                    path,
                    "conflict texts match after NFKC/whitespace normalization",
                )
        elif check is not None:
            _fail(
                "cross_check_status_mismatch",
                path,
                "born-digital cell evidence requires cross_checked or conflict status",
            )


def canonical_json_bytes(value: Any) -> bytes:
    """Encode the repository's explicit deterministic JSON profile.

    This is sorted-key, compact, UTF-8 JSON with non-finite numbers forbidden;
    it is named ``ultra.canonical-json.v1`` and is not a claim of RFC 8785.
    """

    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        _fail(
            "noncanonical_json",
            "$",
            f"value cannot be encoded as {CANONICAL_JSON_PROFILE}: {exc}",
        )


def parse_deployment_attestation(payload: bytes) -> dict[str, Any]:
    """Validate the statement of which model and runtime an endpoint serves."""

    try:
        document = json.loads(payload)
    except ValueError:
        _fail("invalid_attestation", "$", "expected JSON")
    attestation = dict(_mapping(document, "$"))
    _require_exact_keys(
        attestation,
        "$",
        required={
            "schema",
            "authority",
            "request_model_id",
            "model_id",
            "model_revision",
            "runtime_identity",
            "response_system_fingerprint",
        },
    )
    if attestation["schema"] != DEPLOYMENT_ATTESTATION_SCHEMA:
        _fail("unsupported_schema", "$.schema", f"expected {DEPLOYMENT_ATTESTATION_SCHEMA!r}")
    _identifier(attestation["authority"], "$.authority")
    _text(attestation["request_model_id"], "$.request_model_id", maximum=256)
    _qwen_model(attestation["model_id"], "$.model_id")
    _immutable_revision(attestation["model_revision"], "$.model_revision")
    _runtime_identity(attestation["runtime_identity"], "$.runtime_identity")
    _optional_text(
        attestation["response_system_fingerprint"], "$.response_system_fingerprint", maximum=256
    )
    if canonical_json_bytes(attestation) != payload:  # also when a key was given twice
        _fail("noncanonical_json", "$", f"expected {CANONICAL_JSON_PROFILE}")
    return attestation


def seal_paper_table_evidence(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an unsealed closed-schema payload and append its canonical digest."""

    _mapping(payload, "$")
    if payload.get("schema") != PAPER_TABLE_EVIDENCE_SCHEMA:
        _fail("unsupported_schema", "$.schema", f"expected {PAPER_TABLE_EVIDENCE_SCHEMA!r}")
    _require_exact_keys(
        payload,
        "$",
        required={
            "schema",
            "source",
            "inference",
            "extraction_spec",
            "table",
            "prompt_injection_neutrality",
        },
        optional={"born_digital_cross_check"},
    )
    source = _parse_source(payload["source"])
    inference = _parse_inference(payload["inference"])
    extraction_spec = parse_extraction_spec(
        payload["extraction_spec"],
        width_px=source.render.width_px,
        height_px=source.render.height_px,
    )
    table = _parse_table(payload["table"], render=source.render, region=source.region)
    prompt_metadata = _parse_prompt_injection_neutrality(payload["prompt_injection_neutrality"])
    cross_check = (
        _parse_born_digital_cross_check(payload["born_digital_cross_check"], table=table)
        if "born_digital_cross_check" in payload
        else None
    )
    _validate_cross_check_semantics(table, cross_check)
    _validate_extraction_semantics(
        extraction_spec,
        source=source,
        inference=inference,
        table=table,
    )
    _validate_cell_geometry(table, source=source, inference=inference)
    evidence: dict[str, Any] = {
        "schema": PAPER_TABLE_EVIDENCE_SCHEMA,
        "source": source.as_dict(),
        "inference": inference.as_dict(),
        "extraction_spec": extraction_spec.as_dict(),
        "table": table.as_dict(),
        "prompt_injection_neutrality": prompt_metadata.as_dict(),
    }
    if cross_check is not None:
        evidence["born_digital_cross_check"] = cross_check.as_dict()
    evidence["evidence_sha256"] = hashlib.sha256(canonical_json_bytes(evidence)).hexdigest()
    return evidence
