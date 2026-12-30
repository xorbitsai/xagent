from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from xagent.core.agent.runtime import PatternRuntime
from xagent.core.agent.visualization import (
    VisualizationSpec,
    VisualizationV1,
    visualization_fallback,
    visualization_metadata,
)

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "visualization"
WEEKLY = (
    Path(__file__).resolve().parents[3]
    / "frontend/tests/fixtures/visualization/weekly.json"
)
MAX_PAYLOAD_BYTES = 32 * 1024


@pytest.fixture
def weekly() -> dict[str, Any]:
    return json.loads(WEEKLY.read_text(encoding="utf-8"))


def test_fixture_and_schema_snapshot(weekly: dict[str, Any]) -> None:
    assert [row[1] for row in weekly["rows"]] == [5, 8, 0, 7, 6, 3, 9]
    assert VisualizationV1.model_validate(weekly).model_dump(mode="json") == weekly
    expected = json.loads((FIXTURES_DIR / "v1.schema.json").read_text(encoding="utf-8"))
    assert VisualizationV1.model_json_schema() == expected


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version", 2),
        ("version", True),
        ("version", 1.0),
        ("version", "1"),
        ("version", None),
        ("columns", []),
        ("rows", [["2026-12-15"]]),
        ("rows", [["2026-12-15", 5, 4]]),
        ("rows", [["2026-12-15", "5"]]),
        ("rows", [[20261215, 5]]),
        ("rows", [["2026-02-30", 5]]),
        ("rows", [["2026-12-15", 5]] * 101),
        ("views", []),
        ("views", [{"type": "line"}]),
        ("views", [{"type": "bar", "x": "filled", "y": "date"}]),
        ("views", [{"type": "table"}, {"type": "table"}]),
        ("views", [{"type": "bar", "x": "date", "y": "filled"}] * 2),
    ],
)
def test_invalid_mutations(weekly: dict[str, Any], field: str, value: object) -> None:
    weekly[field] = value
    with pytest.raises(ValidationError):
        VisualizationV1.model_validate(weekly)


@pytest.mark.parametrize("case", ["wrong", "oversized", "duplicate"])
def test_invalid_columns(weekly: dict[str, Any], case: str) -> None:
    weekly["views"] = [{"type": "table"}]
    if case == "wrong":
        weekly["columns"][0]["type"] = "boolean"
    elif case == "oversized":
        weekly["columns"] = [
            {"key": f"c{index}", "type": "string", "label": f"C{index}"}
            for index in range(11)
        ]
        weekly["rows"] = [["x"] * 11]
    else:
        weekly["columns"][1]["key"] = "date"
    with pytest.raises(ValidationError):
        VisualizationV1.model_validate(weekly)


@pytest.mark.asyncio
async def test_payload_limit_uses_compact_utf8_bytes(weekly: dict[str, Any]) -> None:
    weekly["id"] = "0" * 36
    weekly["columns"][0]["type"] = "string"
    weekly["columns"][1]["type"] = "string"
    weekly["views"] = [{"type": "table"}]
    weekly["rows"] = [["", ""] for _ in range(100)]
    encoded = json.dumps(weekly, ensure_ascii=False, separators=(",", ":")).encode()
    full, tail = divmod(MAX_PAYLOAD_BYTES - len(encoded), 256)
    chunks = ["é" * 128] * full + ["é" * (tail // 2) + "x" * (tail % 2)]
    chunks += [""] * (200 - len(chunks))
    weekly["rows"] = [chunks[index : index + 2] for index in range(0, 200, 2)]
    encoded = json.dumps(weekly, ensure_ascii=False, separators=(",", ":")).encode()
    assert len(encoded) == MAX_PAYLOAD_BYTES

    business = {key: weekly[key] for key in ("title", "columns", "rows", "views")}
    spec = VisualizationSpec.model_validate(business)
    events: list[dict[str, Any]] = []
    runtime = PatternRuntime(execution_id="run", outbound_message_handler=events.append)
    await runtime.send_visualization(spec, message_source={"tool_attempt_id": "a"})
    assert len(events) == 1
    visualization = events[0]["metadata"]["visualization"]
    assert len(visualization["id"]) == 36
    assert (
        len(
            json.dumps(
                visualization, ensure_ascii=False, separators=(",", ":")
            ).encode()
        )
        == MAX_PAYLOAD_BYTES
    )

    weekly["rows"][-1][-1] += "x"
    business = {key: weekly[key] for key in ("title", "columns", "rows", "views")}
    short_viz = VisualizationV1.model_validate({**business, "id": "x", "version": 1})
    with pytest.raises(ValidationError, match=r"VisualizationV1.*32 KiB"):
        await runtime.send_visualization(
            short_viz, message_source={"tool_attempt_id": "b"}
        )
    assert len(events) == 1
    with pytest.raises(ValidationError, match=r"VisualizationV1.*32 KiB"):
        VisualizationV1.model_validate(
            {**business, "id": visualization["id"], "version": 1}
        )


def test_fallback_previews_ten_rows(weekly: dict[str, Any]) -> None:
    weekly["rows"] = [[f"2026-12-{day:02d}", day] for day in range(1, 13)]
    fallback = visualization_fallback(VisualizationV1.model_validate(weekly))
    assert fallback.splitlines() == [
        "Shifts filled per day",
        "Date | Filled shifts",
        *[f"2026-12-{day:02d} | {day}" for day in range(1, 11)],
        "Showing the first 10 of 12 rows.",
    ]


@pytest.mark.parametrize(
    "case", ["valid", "expect-response", "invisible", "invalid-data", "mismatch"]
)
def test_visualization_metadata_contract(weekly: dict[str, Any], case: str) -> None:
    viz = VisualizationV1.model_validate(weekly)
    raw: dict[str, Any] = {
        "message_type": "visualization",
        "message": visualization_fallback(viz),
        "metadata": {
            "display": "visualization",
            "visualization": viz.model_dump(mode="json"),
            "tool_attempt_id": "internal",
        },
    }
    if case == "expect-response":
        raw["expect_response"] = True
    elif case == "invisible":
        raw["visible"] = False
    elif case == "invalid-data":
        raw["metadata"]["visualization"]["version"] = 2
    elif case == "mismatch":
        raw["message"] = "stale fallback"
    result = visualization_metadata(raw)
    if case == "valid":
        assert result == {
            "display": "visualization",
            "visualization": raw["metadata"]["visualization"],
        }
    else:
        assert result is None
