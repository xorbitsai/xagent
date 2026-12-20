"""One-shot mid-stream retry before any user-visible output in ReAct."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import openai
import pytest
from pydantic import BaseModel

from xagent.core.agent import ExecutionContext, PatternRuntime, ReActPattern
from xagent.core.agent.pattern.react import react as react_module
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.error import retry_on
from xagent.core.model.chat.types import ChunkType, StreamChunk
from xagent.core.retry.strategy import FixedDelay
from xagent.core.retry.wrapper import create_retry_wrapper

_REQUEST = httpx.Request("POST", "https://gateway.example/v1/chat/completions")


def _upstream_error(code: str = "upstream_error") -> openai.APIError:
    message = "The upstream model stream failed."
    body: dict[str, Any] = {
        "message": message,
        "type": "upstream_error",
        "code": code,
        "param": None,
    }
    return openai.APIError(message, _REQUEST, body=body)


class _CalculatorArgs(BaseModel):
    expression: str


class _FakeTool:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

        class Metadata:
            name = "calculator"
            description = "Evaluate math expressions."

        self.metadata = Metadata()

    def args_type(self) -> type[BaseModel]:
        return _CalculatorArgs

    async def run_json_async(self, args: dict[str, Any]) -> Any:
        self.calls.append(args)
        return {"result": eval(args["expression"], {"__builtins__": {}})}  # noqa: S307


class _OutboundCollector:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def __call__(self, payload: dict[str, Any]) -> None:
        self.events.append(payload)


class _ScriptedStreamLLM(BaseLLM):
    """Each script is one ``stream_chat`` call: chunks yielded, or an error raised."""

    def __init__(self, scripts: list[list[Any]]) -> None:
        self.scripts = scripts
        self.stream_calls: list[dict[str, Any]] = []

    @property
    def abilities(self) -> list[str]:
        return ["chat", "tool_calling"]

    @property
    def model_name(self) -> str:
        return "scripted-stream"

    @property
    def supports_thinking_mode(self) -> bool:
        return False

    async def chat(self, *args: Any, **kwargs: Any) -> str | dict[str, Any]:
        raise AssertionError("streaming ReAct path should not call chat()")

    async def stream_chat(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        self.stream_calls.append(kwargs)
        index = min(len(self.stream_calls) - 1, len(self.scripts) - 1)
        for item in self.scripts[index]:
            if isinstance(item, BaseException):
                raise item
            yield item


def _tool_call_chunk(*, call_id: str, name: str, arguments: str) -> StreamChunk:
    return StreamChunk(
        type=ChunkType.TOOL_CALL,
        tool_calls=[
            {
                "id": call_id,
                "function": {"name": name, "arguments": arguments},
            }
        ],
    )


def _partial_calculator_chunk() -> StreamChunk:
    return _tool_call_chunk(
        call_id="call_1", name="calculator", arguments='{"expression":"2+'
    )


def _final_answer_chunk(answer: str) -> StreamChunk:
    return _tool_call_chunk(
        call_id="call_final",
        name="final_answer",
        arguments=json.dumps({"answer": answer}),
    )


def _wrapped(llm: _ScriptedStreamLLM) -> BaseLLM:
    return create_retry_wrapper(
        llm,
        BaseLLM,  # type: ignore[type-abstract]
        retry_methods={"chat", "vision_chat", "stream_chat"},
        strategy=FixedDelay(delay_ms=0),
        max_retries=2,
        retry_on=retry_on,
    )


@pytest.mark.asyncio
async def test_midstream_drop_after_partial_tool_call_retries_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(react_module, "_MIDSTREAM_RETRY_DELAY_SECONDS", 0)
    llm = _ScriptedStreamLLM(
        [
            [_partial_calculator_chunk(), _upstream_error()],
            [_final_answer_chunk("Recovered answer."), StreamChunk(type=ChunkType.END)],
        ]
    )
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    context = ExecutionContext(system_prompt="You are helpful.", execution_id="task-1")
    context.add_user_message("Question")
    outbound = _OutboundCollector()
    runtime = PatternRuntime(execution_id="task-1", outbound_message_handler=outbound)

    result = await pattern.run(
        context=context, tools=[tool], llm=_wrapped(llm), runtime=runtime
    )

    assert result["success"] is True
    assert result["response"] == "Recovered answer."
    assert len(llm.stream_calls) == 2
    assert tool.calls == []
    assert [event["type"] for event in outbound.events] == [
        "final_answer_start",
        "final_answer_delta",
        "final_answer_end",
    ]


@pytest.mark.asyncio
async def test_midstream_drop_after_visible_answer_does_not_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(react_module, "_MIDSTREAM_RETRY_DELAY_SECONDS", 0)
    llm = _ScriptedStreamLLM(
        [
            [_final_answer_chunk("Partial answer."), _upstream_error()],
            [_final_answer_chunk("Second answer."), StreamChunk(type=ChunkType.END)],
        ]
    )
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    context = ExecutionContext(system_prompt="You are helpful.", execution_id="task-1")
    context.add_user_message("Question")
    outbound = _OutboundCollector()
    runtime = PatternRuntime(execution_id="task-1", outbound_message_handler=outbound)

    with pytest.raises(openai.APIError):
        await pattern.run(
            context=context, tools=[tool], llm=_wrapped(llm), runtime=runtime
        )

    assert len(llm.stream_calls) == 1
    event_types = [event["type"] for event in outbound.events]
    assert event_types.count("final_answer_start") == 1
    assert "final_answer_end" not in event_types
    assert event_types[-1] == "final_answer_error"


@pytest.mark.asyncio
async def test_stream_failure_before_any_chunk_is_not_retried_again_by_react(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(react_module, "_MIDSTREAM_RETRY_DELAY_SECONDS", 0)
    llm = _ScriptedStreamLLM([[_upstream_error()]])
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    context = ExecutionContext(system_prompt="You are helpful.", execution_id="task-1")
    context.add_user_message("Question")
    outbound = _OutboundCollector()
    runtime = PatternRuntime(execution_id="task-1", outbound_message_handler=outbound)

    with pytest.raises(openai.APIError):
        await pattern.run(
            context=context, tools=[tool], llm=_wrapped(llm), runtime=runtime
        )

    # RetryWrapper already used its two attempts before any chunk was yielded.
    assert len(llm.stream_calls) == 2


@pytest.mark.asyncio
async def test_midstream_retry_is_bounded_to_one_shot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(react_module, "_MIDSTREAM_RETRY_DELAY_SECONDS", 0)
    llm = _ScriptedStreamLLM(
        [
            [_partial_calculator_chunk(), _upstream_error()],
            [_partial_calculator_chunk(), _upstream_error()],
            [_final_answer_chunk("Too late."), StreamChunk(type=ChunkType.END)],
        ]
    )
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    context = ExecutionContext(system_prompt="You are helpful.", execution_id="task-1")
    context.add_user_message("Question")
    outbound = _OutboundCollector()
    runtime = PatternRuntime(execution_id="task-1", outbound_message_handler=outbound)

    with pytest.raises(openai.APIError):
        await pattern.run(
            context=context, tools=[tool], llm=_wrapped(llm), runtime=runtime
        )

    assert len(llm.stream_calls) == 2
