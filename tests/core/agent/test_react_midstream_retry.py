"""Mid-stream replay before any user-visible output in ReAct."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import openai
import pytest
from pydantic import BaseModel

from xagent.core.agent import ExecutionContext, PatternRuntime, ReActPattern
from xagent.core.agent.pattern.final_answer_stream import ReActFinalAnswerStreamer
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


class _AckTimeoutOnStart:
    """Publishes the START frame, then times out waiting for acknowledgement."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def __call__(self, payload: dict[str, Any]) -> None:
        self.events.append(payload)
        if payload.get("type") == "final_answer_start":
            raise httpx.ReadTimeout("acknowledgement timed out")


class _StartPendingOutbound:
    """Holds the START acknowledgement open until released."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, payload: dict[str, Any]) -> None:
        if payload.get("type") == "final_answer_start":
            self.entered.set()
            await self.release.wait()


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


class _EndThenFallbackLLM(BaseLLM):
    """Stream ends without payload, then its non-streaming fallback fails."""

    def __init__(self) -> None:
        self.stream_calls = 0
        self.chat_calls = 0

    @property
    def abilities(self) -> list[str]:
        return ["chat", "tool_calling"]

    @property
    def model_name(self) -> str:
        return "end-then-fallback"

    @property
    def supports_thinking_mode(self) -> bool:
        return False

    async def chat(self, *args: Any, **kwargs: Any) -> str | dict[str, Any]:
        self.chat_calls += 1
        raise _upstream_error()

    async def stream_chat(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        self.stream_calls += 1
        yield StreamChunk(type=ChunkType.END)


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


def _complete_calculator_chunk() -> StreamChunk:
    return _tool_call_chunk(
        call_id="call_1", name="calculator", arguments='{"expression":"7*6"}'
    )


def _final_answer_chunk(answer: str) -> StreamChunk:
    return _tool_call_chunk(
        call_id="call_final",
        name="final_answer",
        arguments=json.dumps({"answer": answer}),
    )


def _wrapped(llm: BaseLLM, *, max_retries: int = 2) -> BaseLLM:
    return create_retry_wrapper(
        llm,
        BaseLLM,  # type: ignore[type-abstract]
        retry_methods={"chat", "vision_chat", "stream_chat"},
        strategy=FixedDelay(delay_ms=0),
        max_retries=max_retries,
        retry_on=retry_on,
    )


def _react_runtime(outbound: Any) -> tuple[ExecutionContext, PatternRuntime]:
    context = ExecutionContext(system_prompt="You are helpful.", execution_id="task-1")
    context.add_user_message("Question")
    return context, PatternRuntime(
        execution_id="task-1", outbound_message_handler=outbound
    )


@pytest.mark.asyncio
async def test_midstream_drop_after_partial_tool_call_retries_once() -> None:
    llm = _ScriptedStreamLLM(
        [
            [_partial_calculator_chunk(), _upstream_error()],
            [_final_answer_chunk("Recovered answer."), StreamChunk(type=ChunkType.END)],
        ]
    )
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    outbound = _OutboundCollector()
    context, runtime = _react_runtime(outbound)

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
async def test_midstream_drop_after_visible_answer_does_not_retry() -> None:
    llm = _ScriptedStreamLLM(
        [
            [_final_answer_chunk("Partial answer."), _upstream_error()],
            [_final_answer_chunk("Second answer."), StreamChunk(type=ChunkType.END)],
        ]
    )
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    outbound = _OutboundCollector()
    context, runtime = _react_runtime(outbound)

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
async def test_stream_failure_before_any_chunk_is_not_retried_again_by_react() -> None:
    llm = _ScriptedStreamLLM([[_upstream_error()]])
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    outbound = _OutboundCollector()
    context, runtime = _react_runtime(outbound)

    with pytest.raises(openai.APIError):
        await pattern.run(
            context=context, tools=[tool], llm=_wrapped(llm), runtime=runtime
        )

    # RetryWrapper already used its two attempts before any chunk was yielded.
    assert len(llm.stream_calls) == 2


@pytest.mark.asyncio
async def test_midstream_replay_shares_the_configured_retry_budget() -> None:
    """Mid-stream replay draws from the configured retry budget, not a separate cap."""
    llm = _ScriptedStreamLLM(
        [
            [_partial_calculator_chunk(), _upstream_error()],
            [_partial_calculator_chunk(), _upstream_error()],
            [_final_answer_chunk("Too late."), StreamChunk(type=ChunkType.END)],
        ]
    )
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    outbound = _OutboundCollector()
    context, runtime = _react_runtime(outbound)

    with pytest.raises(openai.APIError):
        await pattern.run(
            context=context, tools=[tool], llm=_wrapped(llm), runtime=runtime
        )

    assert len(llm.stream_calls) == 2


@pytest.mark.asyncio
async def test_single_attempt_config_makes_no_second_request_after_partial_fragment() -> (
    None
):
    llm = _ScriptedStreamLLM(
        [
            [_partial_calculator_chunk(), _upstream_error()],
            [
                _final_answer_chunk("Must not be requested."),
                StreamChunk(type=ChunkType.END),
            ],
        ]
    )
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    outbound = _OutboundCollector()
    context, runtime = _react_runtime(outbound)

    with pytest.raises(openai.APIError):
        await pattern.run(
            context=context,
            tools=[tool],
            llm=_wrapped(llm, max_retries=1),
            runtime=runtime,
        )

    assert len(llm.stream_calls) == 1


@pytest.mark.asyncio
async def test_pre_yield_failure_then_partial_drop_still_uses_configured_budget() -> (
    None
):
    llm = _ScriptedStreamLLM(
        [
            [_upstream_error()],
            [_partial_calculator_chunk(), _upstream_error()],
            [
                _final_answer_chunk("Must not be requested."),
                StreamChunk(type=ChunkType.END),
            ],
        ]
    )
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    outbound = _OutboundCollector()
    context, runtime = _react_runtime(outbound)

    with pytest.raises(openai.APIError):
        await pattern.run(
            context=context,
            tools=[tool],
            llm=_wrapped(llm, max_retries=2),
            runtime=runtime,
        )

    assert len(llm.stream_calls) == 2


@pytest.mark.asyncio
async def test_discarded_partial_tool_arguments_are_not_concatenated() -> None:
    llm = _ScriptedStreamLLM(
        [
            [_partial_calculator_chunk(), _upstream_error()],
            [_complete_calculator_chunk(), StreamChunk(type=ChunkType.END)],
            [_final_answer_chunk("Recovered."), StreamChunk(type=ChunkType.END)],
        ]
    )
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    outbound = _OutboundCollector()
    context, runtime = _react_runtime(outbound)

    result = await pattern.run(
        context=context,
        tools=[tool],
        llm=_wrapped(llm, max_retries=3),
        runtime=runtime,
    )

    assert result["success"] is True
    assert result["response"] == "Recovered."
    assert len(llm.stream_calls) == 3
    assert tool.calls == [{"expression": "7*6"}]


@pytest.mark.asyncio
async def test_discarded_partial_final_answer_arguments_are_not_concatenated() -> None:
    llm = _ScriptedStreamLLM(
        [
            [
                _tool_call_chunk(
                    call_id="call_final", name="final_answer", arguments='{"ans'
                ),
                _upstream_error(),
            ],
            [_final_answer_chunk("Recovered."), StreamChunk(type=ChunkType.END)],
        ]
    )
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    outbound = _OutboundCollector()
    context, runtime = _react_runtime(outbound)

    result = await pattern.run(
        context=context,
        tools=[tool],
        llm=_wrapped(llm, max_retries=2),
        runtime=runtime,
    )

    assert result["success"] is True
    assert result["response"] == "Recovered."
    assert len(llm.stream_calls) == 2
    assert [event["type"] for event in outbound.events] == [
        "final_answer_start",
        "final_answer_delta",
        "final_answer_end",
    ]
    deltas = "".join(
        event["delta"]
        for event in outbound.events
        if event["type"] == "final_answer_delta"
    )
    assert deltas == "Recovered."


@pytest.mark.asyncio
async def test_start_attempted_is_set_before_the_start_call_finishes() -> None:
    outbound = _StartPendingOutbound()
    _context, runtime = _react_runtime(outbound)
    streamer = ReActFinalAnswerStreamer(runtime)

    pending = asyncio.create_task(
        streamer.handle_chunk(_final_answer_chunk("Partial answer."))
    )
    await asyncio.wait_for(outbound.entered.wait(), 1.0)
    assert streamer.emitter.start_attempted is True
    assert streamer.can_discard_stream() is False

    outbound.release.set()
    await pending
    assert streamer.emitter.start_attempted is True
    assert streamer.can_discard_stream() is False


@pytest.mark.asyncio
async def test_start_timeout_still_marks_start_attempted() -> None:
    _context, runtime = _react_runtime(_AckTimeoutOnStart())
    streamer = ReActFinalAnswerStreamer(runtime)

    with pytest.raises(httpx.ReadTimeout):
        await streamer.handle_chunk(_final_answer_chunk("Partial answer."))

    assert streamer.emitter.start_attempted is True
    assert streamer.can_discard_stream() is False


@pytest.mark.asyncio
async def test_provider_failure_after_start_attempt_is_not_replayed() -> None:
    llm = _ScriptedStreamLLM(
        [
            [_final_answer_chunk("Partial answer."), _upstream_error()],
            [_final_answer_chunk("Second answer."), StreamChunk(type=ChunkType.END)],
        ]
    )
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    context, runtime = _react_runtime(None)

    with pytest.raises(openai.APIError):
        await pattern.run(
            context=context,
            tools=[tool],
            llm=_wrapped(llm, max_retries=2),
            runtime=runtime,
        )

    assert len(llm.stream_calls) == 1


@pytest.mark.asyncio
async def test_outbound_start_timeout_is_not_replayed() -> None:
    llm = _ScriptedStreamLLM(
        [
            [_final_answer_chunk("Partial answer."), StreamChunk(type=ChunkType.END)],
            [_final_answer_chunk("Second answer."), StreamChunk(type=ChunkType.END)],
        ]
    )
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    outbound = _AckTimeoutOnStart()
    context, runtime = _react_runtime(outbound)

    with pytest.raises(httpx.ReadTimeout):
        await pattern.run(
            context=context,
            tools=[tool],
            llm=_wrapped(llm, max_retries=3),
            runtime=runtime,
        )

    assert len(llm.stream_calls) == 1
    starts = [
        event for event in outbound.events if event["type"] == "final_answer_start"
    ]
    assert len(starts) == 1


@pytest.mark.asyncio
async def test_non_streaming_fallback_failure_does_not_restart_the_stream() -> None:
    llm = _EndThenFallbackLLM()
    pattern = ReActPattern(max_iterations=3)
    tool = _FakeTool()
    outbound = _OutboundCollector()
    context, runtime = _react_runtime(outbound)

    with pytest.raises(openai.APIError):
        await pattern.run(
            context=context,
            tools=[tool],
            llm=_wrapped(llm, max_retries=1),
            runtime=runtime,
        )

    assert llm.stream_calls == 1
    assert llm.chat_calls == 1
