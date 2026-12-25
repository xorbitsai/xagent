import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from unittest.mock import AsyncMock

import pytest

from xagent.core.model.duplex import SessionConfig
from xagent.core.model.duplex.events import (
    ImageInput,
    InputEvent,
    OutputEvent,
    ResponseCompleted,
    TextDelta,
    TextInput,
    ToolCall,
    ToolResult,
)
from xagent.core.model.duplex.session import DuplexSession


class MockDuplex:
    closed = False

    async def stream(
        self, inputs: AsyncIterator[InputEvent], config: SessionConfig
    ) -> AsyncGenerator[OutputEvent, None]:
        try:
            yield ToolCall("one", "lookup", {})
            yield ToolCall("two", "lookup", {})
            async for event in inputs:
                if isinstance(event, TextInput):
                    yield TextDelta("r", event.text)
                elif isinstance(event, ToolResult):
                    yield ResponseCompleted(event.call_id, event.content)
        finally:
            self.closed = True


@pytest.mark.asyncio
async def test_live_input_and_out_of_order_results() -> None:
    model = MockDuplex()
    emit = AsyncMock()
    session = DuplexSession(emit)
    async with asyncio.timeout(3), session.open(model, SessionConfig("hello")):
        assert await session.decision() == ToolCall("one", "lookup", {})
        assert await session.decision() == ToolCall("two", "lookup", {})
        await session.send(TextInput("user", "progress?"))
        for key in ("two", "one"):
            await session.send(ToolResult(key, "ok"))
            assert await session.decision() == ResponseCompleted(key, "ok")
        emit.assert_awaited_once_with(TextDelta("r", "progress?"))
    assert model.closed
    with pytest.raises(EOFError):
        await session.send(TextInput("late", "ignored"))


@pytest.mark.asyncio
async def test_disconnect_wakes_reader() -> None:
    session = DuplexSession(AsyncMock(side_effect=ConnectionError("disconnected")))
    async with asyncio.timeout(3), session.open(MockDuplex(), SessionConfig("")):
        await session.decision()
        await session.decision()
        await session.send(TextInput("user", "progress?"))
        with pytest.raises(ConnectionError, match="disconnected"):
            await session.decision()


@pytest.mark.asyncio
async def test_interrupted_response_drops_late_tool_and_text() -> None:
    from xagent.core.model.duplex.events import ResponseInterrupted

    class Interrupted:
        async def stream(
            self, inputs: AsyncIterator[InputEvent], config: SessionConfig
        ) -> AsyncGenerator[OutputEvent, None]:
            yield ResponseInterrupted("old")
            yield ToolCall("late", "send", {}, response_id="old")
            yield TextDelta("old", "stale")
            yield ResponseCompleted("old", "stale")
            yield ResponseCompleted("new", "OK")

    emit = AsyncMock()
    session = DuplexSession(emit)
    async with session.open(Interrupted(), SessionConfig("")):
        assert await session.decision() == ResponseInterrupted("old")
        assert await session.decision() == ResponseCompleted("new", "OK")
    emit.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancelled_readiness_does_not_consume_decision() -> None:
    session = DuplexSession(AsyncMock())
    async with session.open(MockDuplex(), SessionConfig("")):
        await session.decision()
        await session.decision()
        ready = asyncio.create_task(session.wait_readable())
        await asyncio.sleep(0)
        await session.send(ToolResult("two", "ok"))
        ready.cancel()
        await asyncio.gather(ready, return_exceptions=True)
        async with asyncio.timeout(2):
            assert await session.decision() == ResponseCompleted("two", "ok")


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [True, False])
async def test_preview_lifetime_follows_provider_and_source(disconnect: bool) -> None:
    subscribed = asyncio.Event()
    provider_closed = asyncio.Event()
    source_closed = asyncio.Event()

    async def frames() -> AsyncGenerator[ImageInput, None]:
        try:
            subscribed.set()
            yield ImageInput(b"image", "image/jpeg", 0)
            if disconnect:
                raise ConnectionError("target detached")
            await asyncio.Event().wait()
        finally:
            source_closed.set()

    class Native:
        async def stream(
            self, inputs: AsyncIterator[InputEvent], config: SessionConfig
        ) -> AsyncGenerator[OutputEvent, None]:
            try:
                async for event in inputs:
                    if isinstance(event, ImageInput):
                        yield TextDelta("turn", "frame received")
            finally:
                provider_closed.set()

    session = DuplexSession(AsyncMock())
    async with asyncio.timeout(3):
        async with session.open(Native(), SessionConfig(""), frames=frames):
            await session.send(TextInput("user", "begin"))
            await subscribed.wait()
            if disconnect:
                with pytest.raises(ConnectionError, match="target detached"):
                    await session.decision()
    assert source_closed.is_set() and provider_closed.is_set()
