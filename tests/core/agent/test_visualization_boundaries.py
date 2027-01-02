from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import ValidationError

from xagent.core.agent.visualization import (
    VisualizationSpec,
    VisualizationV1,
    visualization_fallback,
    visualization_metadata,
)


def _payload(**overrides: Any) -> dict[str, Any]:
    return {
        "version": 1,
        "id": "chart-1",
        "title": "Title",
        "columns": [
            {"key": "name", "label": "Name", "type": "string"},
            {"key": "amount", "label": "Amount", "type": "number"},
        ],
        "rows": [["alpha", 1.5]],
        "views": [{"type": "table"}],
        **overrides,
    }


def _text_payload(field: str, value: str) -> dict[str, Any]:
    payload = _payload()
    if field == "title":
        payload["title"] = value
    elif field == "cell":
        payload["rows"][0][0] = value
    else:
        payload["columns"][0][field] = value
    return payload


def _spec(column_type: str, value: Any) -> VisualizationV1:
    return VisualizationV1.model_validate(
        _payload(
            columns=[{"key": "v", "label": "V", "type": column_type}], rows=[[value]]
        )
    )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("title", "a\x00b", "NUL"),
        ("key", "a\x01b", "control characters"),
        ("label", "a\x1fb", "control characters"),
        ("cell", "a\x01b", "control characters"),
        ("title", "a\x7fb", "control characters"),
        ("key", "a\x7fb", "control characters"),
        ("label", "a\x7fb", "control characters"),
        ("cell", "a\x7fb", "control characters"),
        ("title", "\t\n\r", "blank"),
        ("key", "   ", "blank"),
        ("label", "", "at least 1 character"),
        ("title", "a\tb\nc\rd", None),
        ("cell", "a\tb\nc\rd", None),
    ],
)
def test_text_field_validation(field: str, value: str, match: str | None) -> None:
    payload = _text_payload(field, value)
    if match is None:
        assert VisualizationV1.model_validate(payload).id == "chart-1"
    else:
        with pytest.raises(ValidationError, match=match):
            VisualizationV1.model_validate(payload)


@pytest.mark.parametrize("cell", ["", "   ", "\t\n"])
def test_whitespace_cell_survives_history_strip(cell: str) -> None:
    spec = _spec("string", cell)
    message = visualization_fallback(spec).strip()
    assert message.splitlines()[-1] == "—"
    metadata = {
        "display": "visualization",
        "visualization": spec.model_dump(mode="json"),
    }
    data = {"message_type": "visualization", "message": message, "metadata": metadata}
    assert visualization_metadata(data) is not None


def test_numeric_types_preserved_and_negative_zero() -> None:
    for column_type, value in [("integer", 7), ("number", 7), ("number", 1.5)]:
        stored = _spec(column_type, value).model_dump(mode="json")["rows"][0][0]
        assert type(stored) is type(value)
    spec = _spec("number", -0.0)
    stored = spec.model_dump(mode="json")["rows"][0][0]
    assert type(stored) is float and stored == 0.0 and math.copysign(1.0, stored) == 1.0
    assert visualization_fallback(spec).splitlines()[-1] == "0.0"


@pytest.mark.parametrize(
    ("column_type", "value"),
    [
        ("integer", True),
        ("number", False),
        ("integer", 1.0),
        ("number", 1e16),
        ("number", float("inf")),
        ("number", float("nan")),
    ],
)
def test_rejects_invalid_numeric_cells(column_type: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        _spec(column_type, value)


def test_row_json_schema_uses_strict_cell_union() -> None:
    rows = VisualizationSpec.model_json_schema()["properties"]["rows"]
    assert (rows["minItems"], rows["maxItems"]) == (1, 100)
    assert (rows["items"]["minItems"], rows["items"]["maxItems"]) == (1, 10)
    assert rows["items"]["items"] == {
        "anyOf": [
            {"type": "string", "maxLength": 256},
            {"type": "integer"},
            {"type": "number"},
        ]
    }


def test_fallback_escapes_text_and_truncates_rows() -> None:
    spec = VisualizationV1.model_validate(
        _payload(
            title="Line\nOne 2024-01-02: Q1",
            rows=[["a|b: c", 2.5] for _ in range(11)],
        )
    )
    lines = visualization_fallback(spec).splitlines()
    assert lines[:3] == ["Line One 2024-01-02： Q1", "Name | Amount", "a｜b： c | 2.5"]
    assert len(lines) == 13
    assert lines[-1] == "Showing the first 10 of 11 rows."
