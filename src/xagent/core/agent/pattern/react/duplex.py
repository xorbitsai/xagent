"""Bridge duplex decisions into the existing ReAct loop.

The reader may run concurrently with a tool. Only the ReAct coroutine changes
the execution context, admits calls, writes checkpoints or settles usage.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from ....model.asr.base import BaseASR
from ....model.duplex import DuplexModel, SessionConfig
from ....model.duplex.chat import ChatCall, ChatModelAdapter
from ....model.duplex.desktop import DesktopFrames
from ....model.duplex.events import (
    AudioInput,
    Generate,
    InputEvent,
    InputTranscript,
    OutputEvent,
    ResponseCompleted,
    ResponseInterrupted,
    TextInput,
    ToolCall,
    ToolResult,
    Usage,
)
from ....model.duplex.session import DuplexSession
from ....model.tts.base import BaseTTS
from ...context.execution import ExecutionContext
from ...result import tool_result_succeeded
from ...runtime import PatternRuntime


@dataclass(frozen=True, slots=True)
class DuplexOptions:
    """Execution-local dependencies. Never serialize a provider or callback."""

    model: DuplexModel | None = None
    emit: Callable[[OutputEvent], Awaitable[None]] | None = None
    on_open: Callable[[DuplexSession], Awaitable[None]] | None = None
    asr: BaseASR | None = None
    tts: BaseTTS | None = None
    utterance: AudioInput | None = None
    desktop_frames: DesktopFrames | None = None


class DuplexRun(AsyncExitStack):
    def __init__(
        self, options: DuplexOptions, context: ExecutionContext, runtime: PatternRuntime
    ):
        super().__init__()
        self.options = options
        self.context = context
        self.runtime = runtime
        self.session: DuplexSession | None = None
        self.deferred: ToolCall | ResponseCompleted | None = None
        self.transcripts: dict[str, InputTranscript] = {}
        self.usage: dict[str, int] = {}
        self.standalone = False
        self.completed: set[str] = set()
        self.calls: set[str] = set()

    async def emit(self, event: OutputEvent) -> None:
        if self.options.emit:
            await self.options.emit(event)

    def commit_transcript(self, transcript: InputTranscript) -> None:
        """Called by the ReAct writer, never by the concurrent model reader."""
        if not any(
            m.metadata.get("duplex_input_id") == transcript.input_id
            for m in self.context.messages
        ):
            self.context.add_user_message(
                transcript.text, metadata={"duplex_input_id": transcript.input_id}
            )

    async def start(self) -> None:
        audio = self.options.utterance
        if audio and self.options.model is None:
            transcript = await ChatModelAdapter.transcribe_audio(
                self.options.asr, audio
            )
            self.commit_transcript(transcript)

    async def forward(self, start: int) -> None:
        """Forward committed tool results and admitted user messages only."""
        if self.session is None:
            return
        for message in self.context.messages[start:]:
            if message.role == "tool" and message.tool_call_id:
                result = message.metadata.get("raw_result")
                failed = not tool_result_succeeded(result)
                await self.session.send(
                    ToolResult(message.tool_call_id, message.content, failed)
                )
            elif message.role == "user":
                await self.session.send(
                    TextInput(
                        str(message.metadata.get("turn_id") or uuid4()), message.content
                    )
                )

    def add_usage(self, event: Usage) -> None:
        for key, value in event.usage.items():
            self.usage[key] = self.usage.get(key, 0) + value

    async def read_tool(self, allowed: set[str]) -> ToolCall | None:
        """Read one ready event. Keep turn boundaries for the ordinary loop."""
        assert self.session is not None
        event = await self.session.decision()
        if isinstance(event, InputTranscript):
            # Never split an assistant/tool envelope with a user message.
            self.transcripts.setdefault(event.input_id, event)
        elif isinstance(event, Usage):
            self.add_usage(event)
        elif isinstance(event, ResponseInterrupted):
            self.completed.add(event.response_id)
        elif isinstance(event, ToolCall) and event.call_id in self.calls:
            return None
        elif isinstance(event, ToolCall) and event.name in allowed:
            self.calls.add(event.call_id)
            if self.usage:
                usage = self.runtime.record_duplex_usage(
                    {"usage": self.usage}, self.options.model
                )
                if usage:
                    self.context.record_llm_usage(
                        input_tokens=usage[0],
                        output_tokens=usage[1],
                        prompt_message_count=len(self.context.messages),
                    )
                self.usage = {}
            return event
        else:
            self.deferred = event
        return None

    async def infer(self, request: dict[str, Any], invoke: ChatCall) -> Any:
        model = self.options.model
        if model is None:
            # Use a fresh iterator per ordinary request. A failed or preempted
            # stream cannot poison a retry or change the router's selected LLM.
            adapter = ChatModelAdapter(invoke, emit_text=False)

            async def inputs() -> AsyncIterator[InputEvent]:
                yield Generate(request)

            async for event in adapter.stream(inputs(), SessionConfig("")):
                if isinstance(event, ResponseCompleted):
                    return event.response
            raise EOFError("Chat adapter returned no response")

        await self.runtime.admit_duplex_request()
        if self.session is None:
            messages = request["messages"]
            config = SessionConfig(
                instructions="\n".join(
                    str(m["content"]) for m in messages if m["role"] == "system"
                ),
                tools=tuple(request.get("tools") or ()),
                history=tuple(m for m in messages if m["role"] != "system"),
                audio_output=self.options.emit is not None,
            )
            self.session = DuplexSession(self.emit)
            await self.enter_async_context(
                self.session.open(model, config, frames=self.options.desktop_frames)
            )
            if self.options.utterance:
                await self.session.send(self.options.utterance)
            if self.options.on_open:
                await self.options.on_open(self.session)
        # A control call or answer may already have arrived during a tool.
        self.standalone = False
        for transcript in self.transcripts.values():
            self.commit_transcript(transcript)
        self.transcripts.clear()
        if self.deferred is None:
            await self.session.send(Generate(request))
        while True:
            event = self.deferred or await self.runtime.await_duplex_decision(
                self.session
            )
            self.deferred = None
            if isinstance(event, InputTranscript):
                self.commit_transcript(event)
                continue
            if isinstance(event, Usage):
                self.add_usage(event)
                continue
            if isinstance(event, ResponseInterrupted):
                self.completed.add(event.response_id)
                continue
            if isinstance(event, ToolCall):
                if event.call_id in self.calls:
                    continue
                self.calls.add(event.call_id)
                self.standalone = True
                response: dict[str, Any] = {
                    "content": event.text,
                    "tool_calls": [
                        {
                            "id": event.call_id,
                            "name": event.name,
                            "args": event.arguments,
                        }
                    ],
                }
            else:
                if event.response_id in self.completed:
                    continue
                self.completed.add(event.response_id)
                response = (
                    {"content": event.response}
                    if isinstance(event.response, str)
                    else event.response
                )
            if self.usage and "usage" not in response:
                response = {**response, "usage": self.usage}
            self.usage = {}
            self.runtime.record_duplex_usage(response, model)
            return response

    async def finish(self, result: dict[str, Any]) -> None:
        # Speak only the accepted final answer, never raw tool arguments or a
        # response discarded by the protocol retry or output guard.
        output = result.get("output")
        if (
            self.options.model is None
            and self.options.emit
            and self.options.tts
            and result.get("success")
            and isinstance(output, str)
            and output
        ):
            audio = await ChatModelAdapter.synthesize_audio(
                self.options.tts, uuid4().hex, output
            )
            await self.options.emit(audio)
