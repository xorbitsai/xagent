"""Compare the actual ReAct paths, including the tool/checkpoint boundary."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tests.core.agent.test_react_tool_choice_capability import (
    _Calculator,
    _ScriptedLLM,
    _tool_call,
)
from xagent.core.agent import ExecutionContext, PatternRuntime, ReActPattern
from xagent.core.agent.checkpoint import checkpoint_tool_call_in_flight
from xagent.core.agent.pattern.react.duplex import DuplexOptions
from xagent.core.model.chat.token_context import get_token_usage
from xagent.core.model.duplex import SessionConfig
from xagent.core.model.duplex.events import (
    AudioDelta,
    AudioInput,
    Generate,
    InputEvent,
    InputTranscript,
    OutputEvent,
    ResponseCompleted,
    TextDelta,
    TextInput,
    ToolCall,
    ToolResult,
    Usage,
)
from xagent.core.model.duplex.session import DuplexSession


def test_checkpoint_pins_mode() -> None:
    old = ReActPattern()
    enabled = ReActPattern(use_duplex_loop=True)
    state = enabled.get_state()
    enabled.load_state(old.get_state())
    assert not enabled.use_duplex_loop
    old.load_state(state)
    assert old.use_duplex_loop
    with pytest.raises(ValueError, match="original duplex"):
        old.load_state({**state, "native_duplex": True})


@pytest.mark.asyncio
async def test_adapter_matches_chat_execution() -> None:
    async def run(enabled: bool) -> Any:
        llm = _ScriptedLLM(
            [
                _tool_call("calculator", {"expression": "2+2"}, "work"),
                {
                    "content": "The answer is 4.",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            ],
            supports_forced_tool_choice=False,
        )
        tool = _Calculator()
        ctx = ExecutionContext(execution_id="compare")
        ctx.add_user_message("Calculate 2+2.")
        runtime = PatternRuntime(execution_id="compare")
        result = await ReActPattern(use_duplex_loop=enabled, tool_choice="auto").run(
            context=ctx, tools=[tool], llm=llm, runtime=runtime
        )
        assert result["success"] and len(tool.calls) == 1
        return (
            result["output"],
            tool.calls,
            [(m.role, m.content, m.tool_call_id) for m in ctx.messages],
            [c["label"] for c in runtime.checkpoints],
            ctx.get_total_token_usage(),
            [c["tool_choice"] for c in llm.calls],
        )

    assert await run(True) == await run(False)


@pytest.mark.asyncio
async def test_model_receives_input_during_tool_without_overwriting_checkpoint() -> (
    None
):
    usage = get_token_usage()
    initial = usage.input_tokens
    started = asyncio.Event()
    release = asyncio.Event()
    runtime = PatternRuntime(execution_id="duplex")
    ctx = ExecutionContext(execution_id="duplex")
    ctx.add_user_message("Calculate 2+2.")
    live: list[DuplexSession] = []

    async def opened(session: DuplexSession) -> None:
        live.append(session)

    class SlowTool(_Calculator):
        async def run_json_async(self, args: dict[str, Any]) -> dict[str, Any]:
            started.set()
            await release.wait()
            return await super().run_json_async(args)

    class Model:
        async def stream(
            self, inputs: AsyncIterator[InputEvent], config: SessionConfig
        ) -> AsyncGenerator[OutputEvent, None]:
            assert config.history and config.tools
            assert isinstance(await anext(inputs), Generate)
            yield ToolCall("work", "calculator", {"expression": "2+2"})
            async for event in inputs:
                if isinstance(event, TextInput):
                    yield InputTranscript(event.input_id, event.text)
                    yield InputTranscript(event.input_id, event.text)
                    yield TextDelta("answer", "Still calculating.")
                if isinstance(event, ToolResult):
                    assert event.call_id == "work" and "4" in event.content
                    yield Usage({"input_tokens": 5, "output_tokens": 2})
                    yield ResponseCompleted("answer", "Four.")

    async def emit(event: OutputEvent) -> None:
        assert isinstance(event, TextDelta)
        assert checkpoint_tool_call_in_flight(runtime.last_checkpoint)
        release.set()

    tool = SlowTool()
    pattern = ReActPattern(
        use_duplex_loop=True,
        tool_choice="auto",
        duplex_options=DuplexOptions(model=Model(), emit=emit, on_open=opened),
    )
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        job = group.create_task(
            pattern.run(
                context=ctx,
                tools=[tool],
                llm=_ScriptedLLM([], supports_forced_tool_choice=False),
                runtime=runtime,
            )
        )
        await started.wait()
        await live[0].send(TextInput("extra", "Progress?"))
    assert job.result()["output"] == "Four."
    assert len(tool.calls) == 1
    assert [m.role for m in ctx.messages] == [
        "user",
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert ctx.get_total_token_usage()["input"] == 5
    assert usage.input_tokens == initial + 5


@pytest.mark.asyncio
async def test_voice_is_persisted_as_text_only() -> None:
    import json

    asr, tts, emit = AsyncMock(), AsyncMock(), AsyncMock()
    asr.transcribe.return_value = "Say hello"
    tts.synthesize.return_value = b"spoken audio"
    pattern = ReActPattern(
        use_duplex_loop=True,
        tool_choice="auto",
        duplex_options=DuplexOptions(
            asr=asr,
            tts=tts,
            emit=emit,
            utterance=AudioInput("mic", bytes(320), 16000, 0),
        ),
    )
    ctx = ExecutionContext()
    runtime = PatternRuntime(execution_id=ctx.execution_id)
    llm = _ScriptedLLM(["Hello"], supports_forced_tool_choice=False)
    result = await pattern.run(context=ctx, tools=[], llm=llm, runtime=runtime)
    assert result["success"]
    assert "Say hello" in str(llm.calls[0]["messages"])
    assert emit.await_count == 1
    assert isinstance(emit.await_args.args[0], AudioDelta)
    snapshot = json.dumps(runtime.last_checkpoint)
    assert "Say hello" in snapshot and "spoken audio" not in snapshot
    restored = ExecutionContext.from_dict(json.loads(snapshot)["context"])
    assert [m.content for m in restored.messages] == ["Say hello", "Hello"]


@pytest.mark.asyncio
async def test_stop_closes_blocked_native_session() -> None:
    started, closed = asyncio.Event(), asyncio.Event()

    class Blocked:
        async def stream(
            self, inputs: AsyncIterator[InputEvent], config: SessionConfig
        ) -> AsyncGenerator[OutputEvent, None]:
            try:
                await anext(inputs)
                started.set()
                await asyncio.Event().wait()
                yield ResponseCompleted("late", "never")
            finally:
                closed.set()

    ctx = ExecutionContext()
    ctx.add_user_message("wait")
    runtime = PatternRuntime(execution_id=ctx.execution_id)
    pattern = ReActPattern(
        use_duplex_loop=True, duplex_options=DuplexOptions(model=Blocked())
    )
    async with asyncio.timeout(5):
        job = asyncio.create_task(
            pattern.run(
                context=ctx,
                tools=[],
                llm=_ScriptedLLM([], supports_forced_tool_choice=False),
                runtime=runtime,
            )
        )
        await started.wait()
        runtime.request_interrupt("stop")
        result = await job
    assert not result["success"]
    assert closed.is_set()
    assert all(m.role != "assistant" for m in ctx.messages)
