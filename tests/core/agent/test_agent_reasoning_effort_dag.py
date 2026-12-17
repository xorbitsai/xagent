"""In a DAG run only each step's ReAct loop carries the agent's reasoning
effort; planning and completion assessment do not."""

from __future__ import annotations

import pytest

from xagent.core.agent import ExecutionContext, PatternRuntime
from xagent.core.agent.pattern.dag.dag import DAGPattern
from xagent.core.agent.pattern.dag.plan_generator import LLMPlanGenerator

from .test_agent_tool_choice_forced_steps import _DagLLM
from .test_dag import DAG_COMPLETION_TOOL_NAME, has_tool


class _EffortDagLLM(_DagLLM):
    supports_reasoning_effort = True


@pytest.mark.asyncio
async def test_dag_steps_get_the_effort_and_dag_level_calls_do_not() -> None:
    llm = _EffortDagLLM()
    pattern = DAGPattern(
        LLMPlanGenerator(),
        react_agent_tool_choice="auto",
        react_agent_reasoning_effort="low",
    )
    context = ExecutionContext(execution_id="dag-effort")
    context.add_user_message("Say hello.")

    result = await pattern.run(
        context=context, tools=[], llm=llm, runtime=PatternRuntime()
    )

    assert result["success"] is True
    internal = ("generate_execution_plan", DAG_COMPLETION_TOOL_NAME)
    step_calls = [c for c in llm.calls if not any(has_tool(c, t) for t in internal)]
    dag_calls = [c for c in llm.calls if any(has_tool(c, t) for t in internal)]
    assert [c.get("agent_reasoning_effort") for c in step_calls] == ["low"]
    assert dag_calls and all("agent_reasoning_effort" not in c for c in dag_calls)
