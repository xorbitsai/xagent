"""Steps that need one specific tool stay forced when the agent chose ``auto``.

``agent_tool_choice="auto"`` only changes the ReAct main loop's own turns.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from xagent.core.agent import ExecutionContext, PatternRuntime, ReActPattern
from xagent.core.agent.pattern.dag.dag import DAGPattern
from xagent.core.agent.pattern.dag.plan_generator import LLMPlanGenerator

from .test_dag import (
    DAG_COMPLETION_TOOL_NAME,
    default_completion_assessment_response,
    has_tool,
    plan_tool_response,
)
from .test_react import FakeLLM, FakeSearchTool, FakeTool, final_answer_response


def _call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    function = {"name": name, "arguments": json.dumps(arguments)}
    return {"content": "", "tool_calls": [{"id": call_id, "function": function}]}


@pytest.mark.asyncio
async def test_repeated_tool_decision_stays_forced() -> None:
    llm = FakeLLM(
        [
            _call("s1", "zhipu_web_search", {"query": "AI news", "count": 10}),
            _call("s2", "zhipu_web_search", {"query": "AI news", "count": 5}),
            _call("d1", "react_decision", {"action": "final_answer", "reason": "ok"}),
            final_answer_response("Answer."),
        ]
    )
    context = ExecutionContext()
    context.add_user_message("AI news")
    pattern = ReActPattern(
        max_iterations=3,
        repeated_tool_decision_after_consecutive_tool_calls=2,
        agent_tool_choice="auto",
    )

    result = await pattern.run(context=context, tools=[FakeSearchTool()], llm=llm)

    assert result["success"] is True
    assert [call["tool_choice"] for call in llm.calls[:3]] == [
        "auto",
        "auto",
        "required",
    ]


@pytest.mark.asyncio
async def test_iteration_limit_delivery_stays_forced() -> None:
    answer = {"answer": "2+2 = 4.", "outcome": "partial", "response_language": "en"}
    llm = FakeLLM(
        [
            {
                "tool_calls": [
                    {"id": "w", "name": "calculator", "args": {"expression": "2+2"}}
                ]
            },
            {"tool_calls": [{"id": "d", "name": "final_answer", "args": answer}]},
        ]
    )
    context = ExecutionContext(execution_id="limit-forced")
    context.add_user_message("Calculate 2+2, then 3+3.")

    result = await ReActPattern(max_iterations=1, agent_tool_choice="auto").run(
        context=context, tools=[FakeTool()], llm=llm, runtime=PatternRuntime()
    )

    assert result["completion_outcome"] == "partial"
    assert llm.calls[0]["tool_choice"] == "auto"
    assert llm.calls[-1]["tool_choice"] == {
        "type": "function",
        "function": {"name": "final_answer"},
    }


class _DagLLM:
    """Plans one step, answers it, and assesses completion."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if has_tool(kwargs, "generate_execution_plan"):
            step = {"id": "g", "task": "Greet", "description": "Greet.",
                    "termination_condition": "Greeted.", "completion_evidence": "Hi.",
                    "tool_names": [], "dependencies": []}  # fmt: skip
            return plan_tool_response([step])
        if has_tool(kwargs, DAG_COMPLETION_TOOL_NAME):
            return default_completion_assessment_response(kwargs)
        return final_answer_response("Hello.")


@pytest.mark.asyncio
async def test_dag_steps_get_the_setting() -> None:
    llm = _DagLLM()
    pattern = DAGPattern(LLMPlanGenerator(), react_agent_tool_choice="auto")
    context = ExecutionContext(execution_id="dag-forced")
    context.add_user_message("Say hello.")

    result = await pattern.run(
        context=context, tools=[], llm=llm, runtime=PatternRuntime()
    )

    assert result["success"] is True
    internal = ("generate_execution_plan", DAG_COMPLETION_TOOL_NAME)
    step_calls = [c for c in llm.calls if not any(has_tool(c, t) for t in internal)]
    assert [c["tool_choice"] for c in step_calls] == ["auto"]
