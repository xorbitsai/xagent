"""NUL characters in model tool-call arguments never reach a tool or the answer.

Some models emit the JSON escape ``\\u0000`` inside tool-call arguments where
a quote or an underscore belongs. ``json.loads`` turns it into a literal NUL,
which an MCP server may reject outright and which PostgreSQL text refuses, so
a ``final_answer`` carrying one fails the task when its output is saved
(#4178).
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import pytest

from xagent.core.agent import (
    AutoPattern,
    DAGPattern,
    ExecutionContext,
    LLMPlanGenerator,
    PatternRuntime,
    PlanGenerationRequest,
    ReActPattern,
)
from xagent.core.agent.pattern.auto.auto import DECISION_TOOL_NAME
from xagent.core.agent.pattern.react.nul_characters import strip_nul_from_tool_arguments

from .test_auto import FakeLLM as AutoFakeLLM
from .test_auto import decision_tool_response
from .test_dag import PlanLLM, completion_assessment_response, plan_tool_response
from .test_react import FakeLLM, FakeTool, final_answer_response

_LOGGER_NAME = "xagent.core.agent.pattern.react.nul_characters"


def _tool_call_response(name: str, arguments: Any) -> dict[str, Any]:
    return {
        "content": "",
        "tool_calls": [
            {
                "id": f"call_{name}",
                "function": {"name": name, "arguments": arguments},
            }
        ],
    }


async def _run(llm: FakeLLM, tool: FakeTool) -> dict[str, Any]:
    context = ExecutionContext(system_prompt="You are helpful.", execution_id="task-1")
    context.add_user_message("What is 2+2?")
    runtime = PatternRuntime(execution_id="task-1")
    return await ReActPattern(max_iterations=4).run(
        context=context,
        tools=[tool],
        llm=llm,
        runtime=runtime,
    )


@pytest.mark.asyncio
async def test_work_tool_receives_json_arguments_without_nul() -> None:
    # The wire shape: a JSON string whose value carries the escape where the
    # model meant a quote.
    llm = FakeLLM(
        [
            _tool_call_response("calculator", r'{"expression": "\u00002+2\u0000"}'),
            final_answer_response("2+2 = 4"),
        ]
    )
    tool = FakeTool()

    result = await _run(llm, tool)

    assert result["success"] is True
    assert tool.calls == [{"expression": "2+2"}]


@pytest.mark.asyncio
async def test_work_tool_receives_object_arguments_without_nul() -> None:
    # Some providers hand the arguments over already decoded.
    llm = FakeLLM(
        [
            _tool_call_response("calculator", {"expression": "2+2\x00"}),
            final_answer_response("2+2 = 4"),
        ]
    )
    tool = FakeTool()

    await _run(llm, tool)

    assert tool.calls == [{"expression": "2+2"}]


@pytest.mark.asyncio
async def test_final_answer_carries_no_nul_into_the_result() -> None:
    llm = FakeLLM(
        [
            _tool_call_response(
                "final_answer",
                r'{"response_language": "English", '
                r'"answer": "Signal created for the carer\u0000."}',
            )
        ]
    )

    result = await _run(llm, FakeTool())

    assert result["success"] is True
    assert result["response"] == "Signal created for the carer."


def test_nested_strings_and_keys_lose_their_nul_characters() -> None:
    arguments = {
        "filters": [{"pay\x00group": "assign\x00pay\x00group"}, 3, None, True],
        "\x00note\x00": "held by the carer\x00.",
    }

    assert strip_nul_from_tool_arguments(arguments, tool_name="create_signal") == {
        "filters": [{"paygroup": "assignpaygroup"}, 3, None, True],
        "note": "held by the carer.",
    }


def test_clean_arguments_come_back_unchanged_and_unlogged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    arguments = {"filters": [{"level": "medium"}, 3], "note": "ok"}

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        cleaned = strip_nul_from_tool_arguments(arguments, tool_name="create_signal")

    assert cleaned is arguments
    assert caplog.records == []


def test_stripping_logs_the_tool_but_not_the_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        strip_nul_from_tool_arguments(
            {"note": "private detail\x00"}, tool_name="create_signal"
        )

    [record] = caplog.records
    assert "create_signal" in record.getMessage()
    assert "private detail" not in record.getMessage()


def test_nesting_too_deep_to_walk_passes_the_arguments_on_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    nested: Any = "deep\x00"
    for _ in range(sys.getrecursionlimit() + 100):
        nested = [nested]
    arguments = {"payload": nested}

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        cleaned = strip_nul_from_tool_arguments(arguments, tool_name="create_signal")

    assert cleaned is arguments
    [record] = caplog.records
    assert "create_signal" in record.getMessage()


def test_dag_completion_answer_carries_no_nul() -> None:
    # Think mode reads the run's final answer from its completion assessment,
    # which DAG parses itself rather than through a ReAct step.
    dag = DAGPattern(lambda **_: None)

    assessment = dag._parse_completion_assessment(
        completion_assessment_response(answer="Signal created for the carer\x00.")
    )

    assert assessment.answer == "Signal created for the carer."


@pytest.mark.asyncio
async def test_auto_direct_final_answer_carries_no_nul_into_the_output() -> None:
    # The routing decision's answer becomes the run's output directly.
    llm = AutoFakeLLM(
        [
            decision_tool_response(
                "final_answer",
                "Greeting only.",
                answer="Signal created for the carer\x00.",
            )
        ]
    )
    context = ExecutionContext()
    context.add_user_message("hi")

    result = await AutoPattern().run(
        context=context, tools=[], llm=llm, runtime=PatternRuntime()
    )

    assert result["success"] is True
    assert result["output"] == "Signal created for the carer."


def test_auto_decision_arguments_already_decoded_lose_their_nul() -> None:
    # Some providers hand the arguments over already decoded.
    arguments = AutoPattern()._coerce_arguments(
        {"answer": "done\x00"}, tool_name=DECISION_TOOL_NAME
    )

    assert arguments == {"answer": "done"}


@pytest.mark.asyncio
async def test_dag_plan_steps_carry_no_nul() -> None:
    context = ExecutionContext(execution_id="dag-plan-nul")
    context.add_user_message("Create the signal")
    llm = PlanLLM(
        plan_tool_response(
            [
                {
                    "id": "create",
                    "task": "Create the \x00medium\x00 signal",
                    "dependencies": [],
                    "termination_condition": "Stop after the signal exists.",
                    "completion_evidence": "The tool returned the signal id.",
                    "tool_names": [],
                }
            ]
        )
    )

    plan = await LLMPlanGenerator().generate_plan(
        request=PlanGenerationRequest(
            context=context,
            execution_id="dag-plan-nul",
            available_tool_names=[],
        ),
        llm=llm,
    )

    assert [step.task for step in plan.steps] == ["Create the medium signal"]
