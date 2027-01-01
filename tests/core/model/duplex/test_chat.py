from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest

from xagent.core.model.duplex import SessionConfig
from xagent.core.model.duplex.chat import ChatModelAdapter
from xagent.core.model.duplex.events import (
    AudioDelta,
    AudioInput,
    Generate,
    InputEvent,
    InputTranscript,
    ResponseCompleted,
    ToolResult,
)


@pytest.mark.asyncio
async def test_turn_boundary_and_provider_envelope() -> None:
    request = {
        "messages": [{"role": "user", "content": "look up"}],
        "tool_choice": "auto",
    }
    response = {
        "tool_calls": [{"id": "a"}, {"id": "b"}],
        "_xagent_provider_state": {"opaque": True},
    }
    invoke = AsyncMock(return_value=response)

    async def inputs() -> AsyncIterator[InputEvent]:
        yield ToolResult("b", "ok")
        yield ToolResult("a", "ok")
        invoke.assert_not_called()
        yield Generate(request)

    events = [
        e async for e in ChatModelAdapter(invoke).stream(inputs(), SessionConfig(""))
    ]
    invoke.assert_awaited_once_with(request)
    assert len(events) == 1
    assert isinstance(events[0], ResponseCompleted)
    assert events[0].response is response


@pytest.mark.asyncio
async def test_optional_voice() -> None:
    asr, tts = AsyncMock(), AsyncMock()
    asr.transcribe.return_value = "hi"
    tts.synthesize.return_value = b"wave"
    model = ChatModelAdapter(AsyncMock(return_value="hello"), asr=asr, tts=tts)

    async def inputs() -> AsyncIterator[InputEvent]:
        yield AudioInput("u", bytes(320), 16000, 0)
        yield Generate({"messages": [{"role": "user", "content": "hi"}]})

    events = [
        e async for e in model.stream(inputs(), SessionConfig("", audio_output=True))
    ]
    assert asr.transcribe.await_args.args[0].startswith(b"RIFF")
    assert events[0] == InputTranscript("u", "hi")
    assert isinstance(events[2], AudioDelta)
    assert events[2].data == b"wave"
    tts.synthesize.assert_awaited_once_with("hello", format="wav")
