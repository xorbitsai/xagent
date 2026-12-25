"""One RX producer channel and one TX reader per execution."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager
from typing import TypeVar

from .base import DuplexModel, SessionConfig
from .events import (
    InputEvent,
    InputTranscript,
    OutputEvent,
    ResponseCompleted,
    ResponseInterrupted,
    ToolCall,
    Usage,
)

Decision = ToolCall | ResponseCompleted | ResponseInterrupted | InputTranscript | Usage
T = TypeVar("T")


class DuplexSession:
    """Keep consuming live output even while ReAct is executing a tool.

    Only complete decisions go to the state-owning ReAct loop. Media delivery
    applies backpressure independently of the durable tool scheduler.
    """

    def __init__(self, emit: Callable[[OutputEvent], Awaitable[None]]) -> None:
        self._inputs: asyncio.Queue[InputEvent] = asyncio.Queue(32)
        self._decisions: asyncio.Queue[Decision] = asyncio.Queue(16)
        self._ready = asyncio.Event()
        self._emit = emit
        self.on_interrupt: Callable[[ResponseInterrupted], Awaitable[None]] | None = (
            None
        )
        self._reader: asyncio.Task[None] | None = None

    async def _receive(self) -> AsyncIterator[InputEvent]:
        while True:
            yield await self._inputs.get()

    async def _read(self, model: DuplexModel, config: SessionConfig) -> None:
        async with aclosing(model.stream(self._receive(), config)) as outputs:
            interrupted: set[str] = set()
            async for event in outputs:
                # A cancelled response may still have media or tool frames in
                # flight. Fence them before either output path can see them.
                if isinstance(event, ResponseInterrupted):
                    interrupted.add(event.response_id)
                    # Stop queued playback even while ReAct is awaiting a tool.
                    if self.on_interrupt:
                        await self.on_interrupt(event)
                elif getattr(event, "response_id", None) in interrupted:
                    continue
                if isinstance(
                    event,
                    (
                        ToolCall,
                        ResponseCompleted,
                        ResponseInterrupted,
                        InputTranscript,
                        Usage,
                    ),
                ):
                    # Never deadlock both bounded channels on a runaway provider.
                    self._decisions.put_nowait(event)
                    self._ready.set()
                else:
                    await self._emit(event)

    @asynccontextmanager
    async def open(
        self, model: DuplexModel, config: SessionConfig
    ) -> AsyncIterator[None]:
        if self._reader is not None:
            raise RuntimeError("Session already opened")
        self._reader = asyncio.create_task(self._read(model, config))
        try:
            yield
        finally:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)

    async def _until_closed(self, operation: asyncio.Task[T]) -> T:
        """Wake blocked producers and consumers on disconnect or model failure."""
        assert self._reader is not None
        try:
            await asyncio.wait(
                (operation, self._reader), return_when=asyncio.FIRST_COMPLETED
            )
            if operation.done():
                return operation.result()
            self._reader.result()
            raise EOFError("Model stream ended before a decision")
        finally:
            if not operation.done():
                operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)

    async def send(self, event: InputEvent) -> None:
        if self._reader is None or self._reader.done():
            if self._reader is not None and not self._reader.cancelled():
                self._reader.result()
            raise EOFError("Model stream is closed")
        if not self._inputs.full():
            self._inputs.put_nowait(event)
            return
        await self._until_closed(asyncio.create_task(self._inputs.put(event)))

    async def wait_readable(self) -> None:
        """Race tool completion without removing a decision on cancellation."""
        if self._decisions.empty():
            await self._until_closed(asyncio.create_task(self._ready.wait()))

    async def decision(self) -> Decision:
        # Only the ReAct writer consumes decisions. No other coroutine can
        # drain the queue between the readiness check and get_nowait().
        await self.wait_readable()
        event = self._decisions.get_nowait()
        if self._decisions.empty():
            self._ready.clear()
        return event
