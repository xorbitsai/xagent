"""``show_visualization`` in ReAct and DAG runs."""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from tests.core.agent import test_dag
from tests.core.agent.test_runtime import CheckpointTracer
from xagent.core.agent import ExecutionContext, PatternRuntime, ReActPattern
from xagent.core.agent.pattern.react.react import _VISUALIZATION_NUL_REJECTED_KEY
from xagent.core.agent.visualization import (
    VISUALIZATION_TOOL_NAME,
    current_visualization_context,
)
from xagent.core.tools.adapters.vibe.output_filter_wrapper import (
    OutputFilteredToolWrapper,
)
from xagent.core.tools.adapters.vibe.visualization_tool import ShowVisualizationTool

SHOW_VISUALIZATION = VISUALIZATION_TOOL_NAME
WEEKLY_PATH = (
    Path(__file__).resolve().parents[3]
    / "frontend/tests/fixtures/visualization/weekly.json"
)
WEEKLY = json.loads(WEEKLY_PATH.read_text(encoding="utf-8"))


async def _accept(_payload: dict[str, Any]) -> None:
    """An outbound handler that delivers every message."""


class _ScriptedLLM:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    async def chat(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return self.responses.pop(0)


def _call(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    return {"id": call_id, "name": name, "arguments": args}


def _visualization_args() -> dict[str, Any]:
    return {key: WEEKLY[key] for key in ("title", "columns", "rows", "views")}


def _visualizations(runtime: PatternRuntime) -> list[dict[str, Any]]:
    return [
        message
        for message in runtime.outbound_messages
        if message.get("message_type") == "visualization"
    ]


class _RecordingVisualizationTool(ShowVisualizationTool):
    def __init__(self) -> None:
        super().__init__()
        self.executions: list[dict[str, Any]] = []

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        self.executions.append(dict(args))
        return await super().run_json_async(args)


class _FakeVisualizationTool:
    name = SHOW_VISUALIZATION


def _visualization_tool_variants() -> list[Any]:
    return [
        pytest.param([], False, id="empty-tools"),
        pytest.param([_FakeVisualizationTool()], False, id="same-name-fake"),
        pytest.param([_RecordingVisualizationTool()], True, id="real"),
        pytest.param(
            [
                OutputFilteredToolWrapper(
                    _RecordingVisualizationTool(),
                    max_chars=1000,
                    max_fields=50,
                    max_recursion=5,
                )
            ],
            True,
            id="wrapped-real",
        ),
    ]


def _assert_no_nul_or_leak(value: Any, *leaked: str) -> None:
    if isinstance(value, str):
        assert "\x00" not in value
        for forbidden in leaked:
            assert forbidden not in value
    elif isinstance(value, dict):
        for key, item in value.items():
            _assert_no_nul_or_leak(key, *leaked)
            _assert_no_nul_or_leak(item, *leaked)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _assert_no_nul_or_leak(item, *leaked)


def _tool_observation(messages: list[dict[str, Any]], call_id: str) -> dict[str, Any]:
    [message] = [
        item
        for item in messages
        if item.get("role") == "tool" and item.get("tool_call_id") == call_id
    ]
    prefix = f"Tool {SHOW_VISUALIZATION} returned: "
    content = str(message["content"])
    assert content.startswith(prefix)
    observation = ast.literal_eval(content.removeprefix(prefix))
    assert isinstance(observation, dict)
    return observation


def _assert_nul_rejection(result: dict[str, Any]) -> None:
    assert set(result) == {"success", "shown", "error"}
    assert result["success"] is False
    assert result["shown"] is False
    assert "NUL" in result["error"]
    assert "remove" in result["error"].lower()


@pytest.mark.asyncio
async def test_react_shows_one_visualization_and_rejects_model_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from xagent.core.tools.adapters.vibe.config import ToolConfig
    from xagent.core.tools.adapters.vibe.factory import ToolFactory
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    monkeypatch.setenv("SANDBOX_ENABLED", "false")
    config = ToolConfig(
        {"workspace": {"base_dir": str(tmp_path), "task_id": "visualization"}}
    )
    monkeypatch.setattr(config, "get_visualization_enabled", lambda: True)
    config._tool_selection_spec = ToolSelectionSpec.from_raw(
        tool_categories=["web_tools"]
    )
    tools = [
        tool
        for tool in await ToolFactory.create_all_tools(config)
        if tool.name == SHOW_VISUALIZATION
    ]
    assert tools

    args = _visualization_args()
    llm = _ScriptedLLM(
        [
            {"tool_calls": [_call(SHOW_VISUALIZATION, "viz-1", **args)]},
            {"tool_calls": [_call(SHOW_VISUALIZATION, "viz-bad", **WEEKLY)]},
            {"content": "Shown.", "done": True},
        ]
    )
    runtime = PatternRuntime(outbound_message_handler=_accept)
    context = ExecutionContext()
    context.add_user_message("Show weekly shifts.")
    pattern = ReActPattern(max_iterations=8)

    result = await pattern.run(context=context, tools=tools, llm=llm, runtime=runtime)

    assert result["success"] is True and result["response"] == "Shown."
    assert pattern.status == "completed"
    offered = {schema["function"]["name"] for schema in llm.calls[0].get("tools", [])}
    assert SHOW_VISUALIZATION in offered
    messages = _visualizations(runtime)
    assert len(messages) == 1
    payload = messages[0]
    assert payload["visible"] is True and payload["shown"] is True
    assert payload["expect_response"] is False
    visualization = payload["metadata"]["visualization"]
    assert visualization == {"id": visualization["id"], "version": 1, **args}
    assert [row[1] for row in visualization["rows"]] == [5, 8, 0, 7, 6, 3, 9]
    assert visualization["id"] != WEEKLY["id"]
    assert pattern._record_for_tool_call_id("viz-1").result == {
        "success": True,
        "shown": True,
        "id": visualization["id"],
    }
    rejected = pattern._record_for_tool_call_id("viz-bad").result
    assert rejected["success"] is False and rejected["shown"] is False
    assert rejected["error"]
    assert WEEKLY["id"] not in rejected["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "leaked"),
    [
        pytest.param(
            {
                **_visualization_args(),
                "rows\x00": [["2026-12-25", 999], *WEEKLY["rows"]],
            },
            ("2026-12-25",),
            id="nul-stripped-shadow-key",
        ),
        pytest.param(
            {
                **_visualization_args(),
                "rows": [
                    ["2026-12-1\x005", *WEEKLY["rows"][0][1:]],
                    *WEEKLY["rows"][1:],
                ],
            },
            ("2026-12-1", "2026-12-15"),
            id="nul-stripped-cell",
        ),
    ],
)
async def test_react_rejects_visualization_calls_after_nul_cleanup(
    arguments: dict[str, Any],
    leaked: tuple[str, ...],
) -> None:
    tool = _RecordingVisualizationTool()
    tracer = CheckpointTracer()
    llm = _ScriptedLLM(
        [
            {"tool_calls": [_call(SHOW_VISUALIZATION, "viz-nul", **arguments)]},
            {"content": "No chart.", "done": True},
        ]
    )
    runtime = PatternRuntime(tracer=tracer, outbound_message_handler=_accept)
    context = ExecutionContext()
    context.add_user_message("Show weekly shifts.")
    pattern = ReActPattern(max_iterations=4)

    result = await pattern.run(
        context=context,
        tools=[tool],
        llm=llm,
        runtime=runtime,
    )

    assert result["success"] is True
    assert tool.executions == []
    assert runtime.outbound_messages == []
    stored_messages = llm.calls[1]["messages"]
    stored_call = next(
        call
        for message in stored_messages
        for call in message.get("tool_calls", [])
        if call.get("id") == "viz-nul"
    )
    assert stored_call["function"]["name"] == SHOW_VISUALIZATION
    assert json.loads(stored_call["function"]["arguments"]) == {
        _VISUALIZATION_NUL_REJECTED_KEY: True
    }

    observation = _tool_observation(stored_messages, "viz-nul")
    _assert_nul_rejection(observation)
    record = pattern._record_for_tool_call_id("viz-nul")
    assert record is not None
    assert record.status == "failed"
    assert record.args == {}
    assert record.result == observation
    assert record.error == observation["error"]

    rejected_checkpoint = next(
        checkpoint
        for checkpoint in tracer.checkpoints
        if checkpoint.get("label") == "after_llm"
        and any(
            call.get("id") == "viz-nul"
            for call in (
                (checkpoint.get("pattern_state") or {})
                .get("last_response", {})
                .get("tool_calls", [])
            )
        )
    )
    checkpoint_state = rejected_checkpoint["pattern_state"]
    [replacement] = [
        call
        for call in checkpoint_state["last_response"]["tool_calls"]
        if call.get("id") == "viz-nul"
    ]
    assert replacement["function"]["name"] == SHOW_VISUALIZATION
    assert json.loads(replacement["function"]["arguments"]) == {
        _VISUALIZATION_NUL_REJECTED_KEY: True
    }

    _assert_no_nul_or_leak(stored_messages, *leaked)
    _assert_no_nul_or_leak(checkpoint_state, *leaked)
    for ledger_entry in pattern.tool_ledger.values():
        _assert_no_nul_or_leak((ledger_entry.args, ledger_entry.result), *leaked)


@pytest.mark.asyncio
async def test_react_forged_marker_and_empty_call_are_not_nul_rejected() -> None:
    tool = _RecordingVisualizationTool()
    args = _visualization_args()
    forged_top = {
        "id": "viz-forged-top",
        "name": SHOW_VISUALIZATION,
        "arguments": args,
        _VISUALIZATION_NUL_REJECTED_KEY: True,
    }
    forged_args = {
        "id": "viz-forged-args",
        "name": SHOW_VISUALIZATION,
        "arguments": {**args, _VISUALIZATION_NUL_REJECTED_KEY: True},
    }
    empty = _call(SHOW_VISUALIZATION, "viz-empty")
    llm = _ScriptedLLM(
        [
            {"tool_calls": [forged_top]},
            {"tool_calls": [forged_args]},
            {"tool_calls": [empty]},
            {"content": "Done.", "done": True},
        ]
    )
    runtime = PatternRuntime(outbound_message_handler=_accept)
    context = ExecutionContext()
    context.add_user_message("Show weekly shifts.")
    pattern = ReActPattern(max_iterations=8)

    normalized_forged = ReActPattern()._normalize_tool_calls(
        [forged_top], tools=[ShowVisualizationTool()]
    )
    assert _VISUALIZATION_NUL_REJECTED_KEY not in normalized_forged[0]
    assert normalized_forged[0]["args"] == args

    result = await pattern.run(
        context=context,
        tools=[tool],
        llm=llm,
        runtime=runtime,
    )

    assert result["success"] is True
    assert len(tool.executions) == 3
    assert tool.executions[0] == args
    assert tool.executions[1] == {**args, _VISUALIZATION_NUL_REJECTED_KEY: True}
    assert tool.executions[2] == {}
    assert len(_visualizations(runtime)) == 1

    stored_messages = llm.calls[-1]["messages"]
    top_record = pattern._record_for_tool_call_id("viz-forged-top")
    assert top_record is not None
    assert top_record.status == "completed"
    assert top_record.result["success"] is True
    assert top_record.result["shown"] is True
    assert _tool_observation(stored_messages, "viz-forged-top") == top_record.result

    for call_id in ("viz-forged-args", "viz-empty"):
        record = pattern._record_for_tool_call_id(call_id)
        assert record is not None
        assert record.status == "failed"
        assert record.result["success"] is False
        assert record.result["shown"] is False
        assert "NUL" not in record.result["error"]
        assert "invalid visualization arguments" in record.result["error"].lower()
        assert _tool_observation(stored_messages, call_id) == record.result


@pytest.mark.parametrize(
    ("tools", "marked"),
    [
        pytest.param(None, False, id="missing-tools"),
        *_visualization_tool_variants(),
    ],
)
def test_visualization_nul_marker_requires_matched_real_tool(
    tools: list[Any] | None,
    marked: bool,
) -> None:
    args = {"title": "Weekly\x00 shifts"}
    replacements: dict[int, dict[str, Any]] = {}
    [normalized] = ReActPattern()._normalize_tool_calls(
        [_call(SHOW_VISUALIZATION, "viz-nul", **args)],
        tools=tools,
        replacements=replacements,
    )

    if marked:
        assert normalized[_VISUALIZATION_NUL_REJECTED_KEY] is True
        assert normalized["args"] == {}
        assert json.loads(replacements[0]["function"]["arguments"]) == {
            _VISUALIZATION_NUL_REJECTED_KEY: True
        }
    else:
        assert _VISUALIZATION_NUL_REJECTED_KEY not in normalized
        assert normalized["args"] == {"title": "Weekly shifts"}
        assert replacements == {}


@pytest.mark.parametrize(("tools", "bound"), _visualization_tool_variants())
def test_visualization_binding_requires_matched_real_tool(
    tools: list[Any],
    bound: bool,
) -> None:
    runtime = PatternRuntime(outbound_message_handler=_accept)
    tool_call = {"id": "viz-context", "name": SHOW_VISUALIZATION}

    with ReActPattern()._bind_visualization_context(tool_call, tools, runtime):
        assert (current_visualization_context() is not None) is bound


@pytest.mark.asyncio
async def test_react_does_not_offer_visualization_without_outbound_handler() -> None:
    args = _visualization_args()
    llm = _ScriptedLLM(
        [
            {"tool_calls": [_call(SHOW_VISUALIZATION, "viz-hidden", **args)]},
            {"content": "Answered in text.", "done": True},
        ]
    )
    runtime = PatternRuntime()
    context = ExecutionContext()
    context.add_user_message("Show weekly shifts.")

    result = await ReActPattern(max_iterations=4).run(
        context=context, tools=[ShowVisualizationTool()], llm=llm, runtime=runtime
    )

    assert result["success"] is True
    offered = {schema["function"]["name"] for schema in llm.calls[0].get("tools", [])}
    assert SHOW_VISUALIZATION not in offered
    assert runtime.outbound_messages == []


@pytest.mark.asyncio
async def test_react_filtered_visualization_nul_call_is_tool_not_found() -> None:
    tool = _RecordingVisualizationTool()
    args = {**_visualization_args(), "title": "Weekly\x00 shifts"}
    llm = _ScriptedLLM(
        [
            {"tool_calls": [_call(SHOW_VISUALIZATION, "viz-filtered-nul", **args)]},
            {"content": "Answered in text.", "done": True},
        ]
    )
    runtime = PatternRuntime()
    context = ExecutionContext()
    context.add_user_message("Show weekly shifts.")
    pattern = ReActPattern(max_iterations=4)

    result = await pattern.run(
        context=context,
        tools=[tool],
        llm=llm,
        runtime=runtime,
    )

    assert result["success"] is True
    assert result["response"] == "Answered in text."
    assert len(llm.calls) == 2
    assert tool.executions == []
    assert runtime.outbound_messages == []
    stored_messages = llm.calls[1]["messages"]
    _assert_no_nul_or_leak(stored_messages)
    observation = _tool_observation(stored_messages, "viz-filtered-nul")
    assert observation["success"] is False
    assert observation["error"].startswith("Tool not found: 'show_visualization'")
    assert "NUL" not in observation["error"]
    assert "retry" not in observation["error"].lower()
    record = pattern._record_for_tool_call_id("viz-filtered-nul")
    assert record is not None
    assert record.status == "failed"
    assert record.args == {**_visualization_args(), "title": "Weekly shifts"}
    assert record.result == observation
    stored_call = next(
        call
        for message in stored_messages
        for call in message.get("tool_calls", [])
        if call.get("id") == "viz-filtered-nul"
    )
    assert json.loads(stored_call["function"]["arguments"]) == record.args


@pytest.mark.asyncio
async def test_dag_step_forwards_step_id_to_visualization() -> None:
    from xagent.core.agent import DAGPattern, PlanStep

    args = _visualization_args()
    script = {
        "Chart shifts": [
            {"tool_calls": [_call(SHOW_VISUALIZATION, "viz-dag", **args)]},
            {"content": "Chart complete.", "done": True},
        ]
    }

    class StepLLM:
        async def chat(self, **kwargs: Any) -> dict[str, Any]:
            if test_dag.has_tool(kwargs, test_dag.DAG_COMPLETION_TOOL_NAME):
                return test_dag.default_completion_assessment_response(kwargs)
            task = test_dag.current_step_task(list(kwargs.get("messages", [])))
            return script[task].pop(0)

    runtime = PatternRuntime(outbound_message_handler=_accept)
    context = ExecutionContext(execution_id="dag-visualization")
    context.add_user_message("Show weekly shifts.")
    step = PlanStep(id="chart", task="Chart shifts", tool_names=[SHOW_VISUALIZATION])
    plan = test_dag.build_plan(step)

    result = await DAGPattern(lambda **_: plan).run(
        context=context,
        tools=[ShowVisualizationTool()],
        llm=StepLLM(),
        runtime=runtime,
    )

    assert result["success"] is True, result
    messages = _visualizations(runtime)
    assert len(messages) == 1
    assert messages[0]["metadata"]["step_id"] == "chart"
    assert messages[0]["metadata"]["dag_step_id"] == "chart"
    assert messages[0]["step_id"] == "chart"
