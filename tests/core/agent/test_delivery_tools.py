from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tests.core.agent import test_auto
from xagent.core.agent import (
    AutoPattern,
    DAGPattern,
    ExecutionContext,
    ExecutionPlan,
    PatternRuntime,
    PlanGenerationRequest,
    PlanGenerator,
)
from xagent.core.agent.pattern.delivery_tools import filter_tools_for_runtime
from xagent.core.agent.visualization import VISUALIZATION_TOOL_NAME
from xagent.core.tools.adapters.vibe.visualization_tool import ShowVisualizationTool


def show_visualization() -> None:
    pass


def _unrelated_tool() -> SimpleNamespace:
    return SimpleNamespace(metadata=SimpleNamespace(name="web_search"))


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "function", "function": {"name": VISUALIZATION_TOOL_NAME}},
        {"name": VISUALIZATION_TOOL_NAME},
        SimpleNamespace(metadata=SimpleNamespace(name=VISUALIZATION_TOOL_NAME)),
        SimpleNamespace(name=VISUALIZATION_TOOL_NAME),
        show_visualization,
    ],
    ids=["schema-function-name", "dict-name", "metadata-name", "name", "dunder-name"],
)
def test_filter_tools_recognizes_visualization_tool_shapes(tool: Any) -> None:
    unrelated = _unrelated_tool()
    filtered = filter_tools_for_runtime([tool, unrelated], SimpleNamespace())
    assert filtered == [unrelated]


def test_filter_tools_respects_delivery_without_mutating_input() -> None:
    visual = ShowVisualizationTool()
    unrelated = _unrelated_tool()
    unnamed = object()
    empty = {}
    tools = [visual, unrelated, unnamed, empty]
    original = list(tools)
    runtime = PatternRuntime()
    assert runtime.delivers_messages is False
    filtered = filter_tools_for_runtime(tools, runtime)
    assert tools == original
    assert tools[0] is visual
    assert filtered == [unrelated, unnamed, empty]
    assert filtered[0] is unrelated
    assert filtered[1] is unnamed
    assert filtered[2] is empty
    delivering = PatternRuntime(outbound_message_handler=lambda payload: None)
    assert delivering.delivers_messages is True
    assert filter_tools_for_runtime(tools, delivering) is tools


@pytest.mark.asyncio
async def test_auto_run_filters_visualization_before_routing() -> None:
    child = test_auto.CapturingChildPattern()
    pattern = AutoPattern(react_pattern=child)  # type: ignore[arg-type]
    context = ExecutionContext(execution_id="auto-delivery-filter")
    context.add_user_message("Search the web")
    unrelated = _unrelated_tool()
    llm = test_auto.FakeLLM(
        [test_auto.decision_tool_response("react", "Needs the execution tool.")]
    )
    runtime = PatternRuntime()
    result = await pattern.run(
        context=context,
        tools=[ShowVisualizationTool(), unrelated],
        llm=llm,
        runtime=runtime,
    )
    assert result["success"] is True
    decision_prompt = llm.calls[0]["messages"][-1]["content"]
    assert "Available execution tool names: web_search." in decision_prompt
    assert VISUALIZATION_TOOL_NAME not in decision_prompt
    assert child.kwargs is not None
    assert child.kwargs["tools"] == [unrelated]


class _CapturingPlanGenerator(PlanGenerator):
    def __init__(self) -> None:
        self.requests: list[PlanGenerationRequest] = []

    async def generate_plan(
        self,
        *,
        request: PlanGenerationRequest,
        llm: Any,
    ) -> ExecutionPlan:
        del llm
        self.requests.append(request)
        raise RuntimeError("stop after plan request")


@pytest.mark.asyncio
async def test_dag_run_filters_visualization_before_planning() -> None:
    generator = _CapturingPlanGenerator()
    context = ExecutionContext(execution_id="dag-delivery-filter")
    context.add_user_message("Search the web")
    unrelated = _unrelated_tool()
    llm = test_auto.FakeLLM([])
    runtime = PatternRuntime()
    result = await DAGPattern(generator).run(
        context=context,
        tools=[ShowVisualizationTool(), unrelated],
        llm=llm,
        runtime=runtime,
    )
    assert result["failure_reason"] == "plan_generation_error"
    assert len(generator.requests) == 1
    assert generator.requests[0].available_tool_names == ["web_search"]
