from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from xagent.core.agent.checkpoint import ExecutionEventPersistenceError
from xagent.core.agent.runtime import PatternRuntime
from xagent.core.agent.visualization import (
    VISUALIZATION_TOOL_NAME,
    VisualizationSpec,
    bind_visualization_context,
)
from xagent.core.guardrails.output import BLOCKED_OUTPUT, OutputDecision
from xagent.core.tools.adapters.vibe.visualization_tool import ShowVisualizationTool

WEEKLY = Path(__file__).parents[3] / "frontend/tests/fixtures/visualization/weekly.json"
FIELDS = ("title", "columns", "rows", "views")
BAR = {"type": "bar", "x": "date", "y": "filled"}
TABLE = {"type": "table"}


def _weekly_args() -> dict[str, Any]:
    raw = json.loads(WEEKLY.read_text(encoding="utf-8"))
    return {field: raw[field] for field in FIELDS}


def _product_price_args() -> dict[str, Any]:
    return {
        "title": "Product prices",
        "columns": [
            {"key": "product", "label": "Product", "type": "string"},
            {"key": "price", "label": "Price", "type": "number"},
        ],
        "rows": [["Widget", 19.5], ["Gadget", 24.0]],
        "views": [TABLE],
    }


def _assert_safe_error(result: dict[str, Any]) -> None:
    assert set(result) == {"success", "shown", "error"}
    assert result["success"] is False and result["shown"] is False
    assert isinstance(result["error"], str) and result["error"]


def _runtime(
    execution_id: str, handler: Any = None, guardrail: Any = None
) -> PatternRuntime:
    return PatternRuntime(
        execution_id=execution_id,
        outbound_message_handler=handler or (lambda payload: None),
        output_guardrail=guardrail,
    )


async def _call(
    runtime: PatternRuntime,
    args: dict[str, Any],
    attempt: str = "attempt-1",
    message_source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source = (
        message_source if message_source is not None else {"tool_attempt_id": attempt}
    )
    with bind_visualization_context(
        send_visualization=runtime.send_visualization,
        message_source=source,
    ):
        await asyncio.sleep(0)
        return await ShowVisualizationTool().run_json_async(args)


class _BlockingGuardrail:
    def __init__(self, secret: str) -> None:
        self.secret, self.seen = secret, []

    async def check(self, content: str, *, structured: bool = False) -> OutputDecision:
        self.seen.append((content, structured))
        return OutputDecision("block", f"blocked: {self.secret}")


def test_tool_name_and_four_field_schema() -> None:
    tool = ShowVisualizationTool()
    schema = tool.args_type().model_json_schema()
    assert tool.name == VISUALIZATION_TOOL_NAME
    assert set(schema["properties"]) == set(schema["required"]) == set(FIELDS)
    assert schema.get("additionalProperties") is False


def test_description_guides_implicit_bar_table_and_output_boundaries() -> None:
    description = ShowVisualizationTool().description
    assert "in-chat visualization" in description
    assert "bar view" in description
    assert "trends" in description
    assert "does not call it a chart" in description
    assert "table view" in description
    assert "row-level detail" in description
    assert "requested format" in description
    assert "text only" in description
    assert "x must be a string or date column" in description
    assert "y an integer or number column" in description
    assert "column keys" in description
    assert "YYYY-MM-DD" in description
    assert "missing" in description
    assert "simulated" in description
    assert "never invent values" in description


@pytest.mark.parametrize(
    "views", [[BAR], [TABLE], [BAR, TABLE]], ids=["bar", "table", "both"]
)
@pytest.mark.asyncio
async def test_weekly_views_keep_rows_and_retry_identity(views: list[dict]) -> None:
    args = {**_weekly_args(), "views": views}
    runtime = _runtime("weekly")
    first = await _call(runtime, args)
    payload = runtime.outbound_messages[0]
    visualization = payload["metadata"]["visualization"]
    assert visualization["views"] == views
    assert visualization["rows"] == args["rows"]
    assert [row[1] for row in visualization["rows"]] == [5, 8, 0, 7, 6, 3, 9]
    assert sum(row[1] for row in visualization["rows"]) == 38
    emitted = {field: visualization[field] for field in FIELDS}
    assert VisualizationSpec.model_validate(
        emitted
    ) == VisualizationSpec.model_validate(args)
    assert first == {"success": True, "shown": True, "id": visualization["id"]}
    retry = await _call(runtime, args)
    assert retry == first
    assert runtime.outbound_messages[1] == payload


@pytest.mark.parametrize(
    "source",
    [{}, {"assistant_message_id": "assistant-1"}],
    ids=["empty", "unstable"],
)
@pytest.mark.asyncio
async def test_missing_stable_identity_does_not_emit(source: dict[str, Any]) -> None:
    runtime = _runtime("missing-identity")
    result = await _call(runtime, _weekly_args(), message_source=source)
    _assert_safe_error(result)
    assert runtime.outbound_messages == []


@pytest.mark.asyncio
async def test_invocation_id_only_succeeds_for_product_price_table() -> None:
    args = _product_price_args()
    source = {"invocation_id": "invoke-product-prices"}
    runtime = _runtime("invocation-only")
    first = await _call(runtime, args, message_source=source)
    payload = runtime.outbound_messages[0]
    visualization = payload["metadata"]["visualization"]
    assert first == {"success": True, "shown": True, "id": visualization["id"]}
    assert payload["metadata"]["invocation_id"] == source["invocation_id"]
    assert "tool_attempt_id" not in payload["metadata"]
    emitted = {field: visualization[field] for field in FIELDS}
    assert VisualizationSpec.model_validate(
        emitted
    ) == VisualizationSpec.model_validate(args)
    retry = await _call(runtime, args, message_source=source)
    assert retry == first
    assert runtime.outbound_messages[1] == payload


@pytest.mark.asyncio
async def test_parallel_context_isolation_and_reset() -> None:
    args = _weekly_args()
    left_rt, right_rt = _runtime("left"), _runtime("right")
    _assert_safe_error(await ShowVisualizationTool().run_json_async(args))
    left, right = await asyncio.gather(
        _call(left_rt, args, "attempt-left"), _call(right_rt, args, "attempt-right")
    )
    assert left["success"] and right["success"]
    assert left["id"] != right["id"]
    assert left["id"] != "attempt-left" and right["id"] != "attempt-right"
    for runtime, result in ((left_rt, left), (right_rt, right)):
        visualization = runtime.outbound_messages[0]["metadata"]["visualization"]
        assert visualization["id"] == result["id"]
    _assert_safe_error(await ShowVisualizationTool().run_json_async(args))
    assert len(left_rt.outbound_messages) == len(right_rt.outbound_messages) == 1


@pytest.mark.parametrize(
    "extra",
    [{"id": "x"}, {"version": 1}, {"action": "append"}, {"product": "SKU-1"}],
    ids=["id", "version", "action", "unrelated-product-data"],
)
@pytest.mark.asyncio
async def test_extra_fields_are_refused(extra: dict[str, Any]) -> None:
    runtime = _runtime("extra")
    result = await _call(runtime, {**_weekly_args(), **extra})
    _assert_safe_error(result)
    assert runtime.outbound_messages == []


@pytest.mark.parametrize("case", ["invalid", "oversized"])
@pytest.mark.asyncio
async def test_invalid_and_oversized_specs_are_refused(case: str) -> None:
    args = _weekly_args()
    if case == "invalid":
        args["views"] = [{"type": "line"}]
    else:
        args["columns"] = [
            {"key": f"c{i}", "label": f"C{i}", "type": "string"} for i in range(10)
        ]
        args["rows"] = [["x" * 256] * 10 for _ in range(100)]
        args["views"] = [TABLE]
    runtime = _runtime(case)
    _assert_safe_error(await _call(runtime, args))
    assert runtime.outbound_messages == []


@pytest.mark.asyncio
async def test_delivery_failure_does_not_echo_raw_exception() -> None:
    raw = "RAW-SQL-CONNECTION-FAILURE-77"

    def fail(_payload: dict[str, Any]) -> None:
        raise RuntimeError(raw)

    runtime = _runtime("delivery-failure", handler=fail)
    result = await _call(runtime, _product_price_args())
    _assert_safe_error(result)
    assert raw not in str(result)


@pytest.mark.asyncio
async def test_execution_event_persistence_error_propagates() -> None:
    def fail(_payload: dict[str, Any]) -> None:
        raise ExecutionEventPersistenceError("event store unavailable")

    runtime = _runtime("persistence-error", handler=fail)
    with pytest.raises(ExecutionEventPersistenceError):
        await _call(runtime, _product_price_args())


@pytest.mark.asyncio
async def test_blocked_guardrail_returns_safe_error_without_raw_secret() -> None:
    secret = "TOP-SECRET-PRODUCT-REVENUE-42"
    args = _product_price_args()
    args["rows"] = [[f"Product {index}", float(index)] for index in range(1, 12)]
    args["rows"].append([secret, 99.0])
    assert len(args["rows"]) > 10
    assert secret not in json.dumps(args["rows"][:10])
    assert args["rows"][-1][0] == secret
    guardrail = _BlockingGuardrail(secret)
    runtime = _runtime("blocked", guardrail=guardrail)
    result = await _call(runtime, args, "attempt-blocked")
    _assert_safe_error(result)
    assert secret not in str(result)
    assert guardrail.seen and guardrail.seen[0][1] is True
    assert secret in guardrail.seen[0][0]
    sent = runtime.outbound_messages[0]
    assert sent["message"] == BLOCKED_OUTPUT and sent["metadata"] == {}
    assert secret not in str(sent)
