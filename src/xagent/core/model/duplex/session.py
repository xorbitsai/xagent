"""One RX producer channel and one TX reader per execution."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager
from typing import TypeVar

from .base import DuplexModel, SessionConfig
from .desktop import DesktopFrames, DuplexStartupError
from .events import (
    ImageInput,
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
        self._inputs: asyncio.Queue[InputEvent | None] = asyncio.Queue(32)
        self._preview: ImageInput | None = None
        self._started = asyncio.Event()
        self._decisions: asyncio.Queue[Decision] = asyncio.Queue(16)
        self._ready = asyncio.Event()
        self._emit = emit
        self._reader: asyncio.Task[None] | None = None

    async def _receive(self) -> AsyncIterator[InputEvent]:
        while True:
            event = await self._inputs.get()
            self._started.set()
            if event is None:
                # A single queued marker preserves FIFO ordering for durable
                # inputs while newer desktop pixels replace an unread preview.
                assert self._preview is not None
                event, self._preview = self._preview, None
            yield event

    async def _pump_frames(self, frames: DesktopFrames, opened: float) -> None:
        await self._started.wait()
        offset = int((asyncio.get_running_loop().time() - opened) * 1000)
        async with aclosing(frames()) as stream:
            async for frame in stream:
                if self._preview is None:
                    if self._inputs.full():
                        continue
                    self._inputs.put_nowait(None)
                self._preview = ImageInput(
                    data=frame.data,
                    mime_type=frame.mime_type,
                    timestamp_ms=offset + frame.timestamp_ms,
                )
        raise EOFError("Desktop preview subscription ended")

    async def _read_with_frames(
        self, model: DuplexModel, config: SessionConfig, frames: DesktopFrames
    ) -> None:
        # A lost grant or a failed provider ends the other side as well.
        # Keep the original exception rather than wrapping it in a task group.
        reader = asyncio.create_task(self._read(model, config))
        pump = asyncio.create_task(
            self._pump_frames(frames, asyncio.get_running_loop().time())
        )
        try:
            done, _ = await asyncio.wait(
                (reader, pump), return_when=asyncio.FIRST_COMPLETED
            )
            if reader in done:
                try:
                    reader.result()
                except Exception as exc:
                    if not self._started.is_set():
                        raise DuplexStartupError(
                            "Desktop model failed to open"
                        ) from exc
                    raise
                if not self._started.is_set():
                    raise DuplexStartupError("Desktop model ended before opening")
            else:
                pump.result()
        finally:
            reader.cancel()
            pump.cancel()
            await asyncio.gather(reader, pump, return_exceptions=True)
            self._preview = None

    async def _read(self, model: DuplexModel, config: SessionConfig) -> None:
        async with aclosing(model.stream(self._receive(), config)) as outputs:
            interrupted: set[str] = set()
            async for event in outputs:
                self._started.set()
                # A cancelled response may still have media or tool frames in
                # flight. Fence them before either output path can see them.
                if isinstance(event, ResponseInterrupted):
                    interrupted.add(event.response_id)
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
        self,
        model: DuplexModel,
        config: SessionConfig,
        *,
        frames: DesktopFrames | None = None,
    ) -> AsyncIterator[None]:
        if self._reader is not None:
            raise RuntimeError("Session already opened")
        self._reader = asyncio.create_task(
            self._read_with_frames(model, config, frames)
            if frames
            else self._read(model, config)
        )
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
