"""``show_visualization`` in ReAct and DAG runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.core.agent import test_dag
from xagent.core.agent import ExecutionContext, PatternRuntime, ReActPattern
from xagent.core.agent.visualization import current_visualization_context
from xagent.core.tools.adapters.vibe.visualization_tool import ShowVisualizationTool

SHOW_VISUALIZATION = "show_visualization"
WEEKLY_PATH = Path(__file__).resolve().parents[2] / "fixtures/visualization/weekly.json"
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
    assert len(_visualizations(runtime)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(
            {
                **_visualization_args(),
                "rows\x00": [[row[0], 999, *row[2:]] for row in WEEKLY["rows"]],
            },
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
            id="nul-stripped-cell",
        ),
    ],
)
async def test_react_rejects_visualization_calls_after_nul_cleanup(
    arguments: dict[str, Any],
) -> None:
    llm = _ScriptedLLM(
        [
            {"tool_calls": [_call(SHOW_VISUALIZATION, "viz-nul", **arguments)]},
            {"content": "No chart.", "done": True},
        ]
    )
    runtime = PatternRuntime(outbound_message_handler=_accept)
    context = ExecutionContext()
    context.add_user_message("Show weekly shifts.")

    result = await ReActPattern(max_iterations=4).run(
        context=context,
        tools=[ShowVisualizationTool()],
        llm=llm,
        runtime=runtime,
    )

    assert result["success"] is True
    assert _visualizations(runtime) == []
    assert runtime.outbound_messages == []
    stored_messages = llm.calls[1]["messages"]
    assert "\x00" not in json.dumps(stored_messages)
    stored_call = next(
        call
        for message in stored_messages
        for call in message.get("tool_calls", [])
        if call.get("id") == "viz-nul"
    )
    assert stored_call["function"] == {
        "name": SHOW_VISUALIZATION,
        "arguments": "{}",
    }


def test_fake_visualization_tool_does_not_get_bound_context() -> None:
    class FakeVisualizationTool:
        name = SHOW_VISUALIZATION

    runtime = PatternRuntime(outbound_message_handler=_accept)
    tool_call = {"id": "viz-fake", "name": SHOW_VISUALIZATION}
    with ReActPattern()._bind_visualization_context(
        tool_call, [FakeVisualizationTool()], runtime
    ):
        assert current_visualization_context() is None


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
