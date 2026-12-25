"""Compare the actual ReAct paths, including the tool/checkpoint boundary."""

import asyncio
import json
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
from xagent.core.agent.service import AgentService
from xagent.core.model.chat.token_context import get_token_usage
from xagent.core.model.duplex import SessionConfig
from xagent.core.model.duplex.desktop import DuplexStartupError
from xagent.core.model.duplex.events import (
    AudioDelta,
    AudioInput,
    Generate,
    ImageInput,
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
@pytest.mark.parametrize("parallel", [False, True])
async def test_adapter_matches_chat_execution(parallel: bool) -> None:
    async def run(enabled: bool) -> Any:
        work = _tool_call("calculator", {"expression": "2+2"}, "work")
        work["tool_calls"].extend(
            _tool_call("calculator", {"expression": "1+3"}, "second")["tool_calls"]
        )
        llm = _ScriptedLLM(
            [
                work,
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
        result = await ReActPattern(
            use_duplex_loop=enabled, tool_choice="auto", tool_parallel_enabled=parallel
        ).run(context=ctx, tools=[tool], llm=llm, runtime=runtime)
        assert result["success"] and len(tool.calls) == 2
        assert [c["label"] for c in runtime.checkpoints].count("before_tool") == 2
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


@pytest.mark.asyncio
async def test_live_tool_completion_frees_slot_before_first_tool_finishes() -> None:
    """B and C must both finish and reach the model before A can return."""
    started, release = asyncio.Event(), asyncio.Event()
    runtime = PatternRuntime(execution_id="live")
    ctx = ExecutionContext(execution_id="live")
    ctx.add_user_message("Calculate three expressions.")
    results: list[str] = []
    snapshots: list[str] = []

    class Calculator(_Calculator):
        async def run_json_async(self, args: dict[str, Any]) -> dict[str, Any]:
            if args["expression"] == "1":
                started.set()
                await release.wait()
            return await super().run_json_async(args)

    class Model:
        async def stream(
            self, inputs: AsyncIterator[InputEvent], config: SessionConfig
        ) -> AsyncGenerator[OutputEvent, None]:
            assert isinstance(await anext(inputs), Generate)
            yield ToolCall("a", "calculator", {"expression": "1"})
            await started.wait()
            yield Usage({"input_tokens": 7, "output_tokens": 3})
            yield ToolCall("b", "calculator", {"expression": "2"})
            yield ToolCall("b", "calculator", {"expression": "2"})
            async for event in inputs:
                if isinstance(event, ToolResult):
                    results.append(event.call_id)
                    if event.call_id in ("b", "c"):
                        snap = runtime.last_checkpoint
                        assert checkpoint_tool_call_in_flight(snap)
                        assert snap is not None
                        snapshots.append(json.dumps(snap))
                        assert [
                            c["id"] for c in snap["pattern_state"]["pending_tool_calls"]
                        ] == ["a"]
                    if event.call_id == "b":
                        yield ToolCall("c", "calculator", {"expression": "3"})
                    elif event.call_id == "c":
                        release.set()
                    else:
                        yield ResponseCompleted("answer", "Done.")

    tool = Calculator()
    pattern = ReActPattern(
        use_duplex_loop=True,
        tool_choice="auto",
        tool_max_concurrency=2,
        duplex_options=DuplexOptions(model=Model()),
    )
    async with asyncio.timeout(5):
        result = await pattern.run(
            context=ctx,
            tools=[tool],
            runtime=runtime,
            llm=_ScriptedLLM([], supports_forced_tool_choice=False),
        )
    assert result["output"] == "Done."
    assert results == ["b", "c", "a"]
    assert [c["id"] for c in ctx.messages[1].tool_calls or []] == ["a", "b", "c"]
    assert [m.tool_call_id for m in ctx.messages if m.role == "tool"] == results
    assert len(tool.calls) == 3

    assert ctx.get_total_token_usage()["total"] == 10
    # Resume the checkpoint taken after B. Only A was outstanding then.
    snapshot = json.loads(snapshots[0])
    restored = ExecutionContext.from_dict(snapshot["context"])

    class Resume:
        async def stream(
            self, inputs: AsyncIterator[InputEvent], config: SessionConfig
        ) -> AsyncGenerator[OutputEvent, None]:
            assert isinstance(await anext(inputs), Generate)
            yield ResponseCompleted("resumed", "Resumed.")
            await asyncio.Event().wait()

    resumed = ReActPattern(duplex_options=DuplexOptions(model=Resume()))
    resumed.load_state(snapshot["pattern_state"])
    retry = _Calculator()
    setattr(retry.metadata, "concurrency_safe", True)
    result = await resumed.run(
        context=restored,
        tools=[retry],
        runtime=PatternRuntime(execution_id="live"),
        llm=_ScriptedLLM([], supports_forced_tool_choice=False),
    )
    assert result["output"] == "Resumed."
    assert retry.calls == [{"expression": "1"}]
    assert [m.tool_call_id for m in restored.messages if m.role == "tool"] == ["b", "a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", [False, True])
async def test_live_tools_drain_before_final_or_cancel_on_stop(stop: bool) -> None:
    started, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    final_sent = asyncio.Event()
    runtime = PatternRuntime(execution_id="drain")
    ctx = ExecutionContext(execution_id="drain")
    ctx.add_user_message("Calculate.")

    class SlowTool(_Calculator):
        async def run_json_async(self, args: dict[str, Any]) -> dict[str, Any]:
            started.set()
            try:
                await release.wait()
                return await super().run_json_async(args)
            finally:
                closed.set()

    class Model:
        async def stream(
            self, inputs: AsyncIterator[InputEvent], config: SessionConfig
        ) -> AsyncGenerator[OutputEvent, None]:
            await anext(inputs)
            yield ToolCall("slow", "calculator", {"expression": "1"})
            await started.wait()
            yield ResponseCompleted("final", "Done.")
            final_sent.set()
            async for event in inputs:
                assert isinstance(event, ToolResult)

    tool = SlowTool()
    pattern = ReActPattern(
        use_duplex_loop=True,
        tool_choice="auto",
        duplex_options=DuplexOptions(model=Model()),
    )
    async with asyncio.timeout(5):
        job = asyncio.create_task(
            pattern.run(
                context=ctx,
                tools=[tool],
                runtime=runtime,
                llm=_ScriptedLLM([], supports_forced_tool_choice=False),
            )
        )
        await final_sent.wait()
        assert not job.done()
        if stop:
            runtime.request_interrupt("stop")
        else:
            release.set()
        result = await job
    assert closed.is_set()
    assert result["success"] is not stop
    if not stop:
        assert result["output"] == "Done."
        assert [m.role for m in ctx.messages] == [
            "user",
            "assistant",
            "tool",
            "assistant",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["planned", "unknown", "committed", "terminal"])
async def test_native_resume_does_not_repeat_uncertain_effects(phase: str) -> None:
    """An unflagged invocation can run once. Only confirmed outcomes can replay."""
    ctx = ExecutionContext(execution_id="effect")
    ctx.add_user_message("Calculate.")
    runtime = PatternRuntime(execution_id="effect")

    class Model:
        async def stream(
            self, inputs: AsyncIterator[InputEvent], config: SessionConfig
        ) -> AsyncGenerator[OutputEvent, None]:
            assert isinstance(await anext(inputs), Generate)
            if not any(m["role"] == "tool" for m in config.history):
                yield ToolCall("one", "calculator", {"expression": "2+2"})
                assert isinstance(await anext(inputs), ToolResult)
            yield ResponseCompleted("answer", "Four.")
            await asyncio.Event().wait()

    options = DuplexOptions(model=Model())
    pattern = ReActPattern(
        use_duplex_loop=True, tool_choice="auto", duplex_options=options
    )
    llm = _ScriptedLLM([], supports_forced_tool_choice=False)
    first = _Calculator()
    async with asyncio.timeout(5):
        await pattern.run(context=ctx, tools=[first], runtime=runtime, llm=llm)
    assert len(first.calls) == 1
    label = "after_llm" if phase == "planned" else "before_tool_batch"
    snapshot = json.loads(
        json.dumps(next(c for c in runtime.checkpoints if c["label"] == label))
    )
    state = snapshot["pattern_state"]
    if phase == "terminal":
        state["tool_ledger"] = pattern.get_state()["tool_ledger"]
    restored = ExecutionContext.from_dict(snapshot["context"])
    resumed = ReActPattern(duplex_options=options)
    resumed.load_state(state)
    retry = _Calculator()
    replay = PatternRuntime(execution_id="effect")
    if phase == "committed":
        replay.load_committed_tool_outcome = AsyncMock(
            return_value={"result": {"result": 4}, "error": None}
        )
    async with asyncio.timeout(5):
        result = await resumed.run(
            context=restored, tools=[retry], runtime=replay, llm=llm
        )
    assert len(retry.calls) == int(phase == "planned")
    if phase == "unknown":
        assert result["status"] == "interrupted"
        assert "calculator (one)" in result["interrupt_reason"]
        assert resumed.pending_tool_calls == state["pending_tool_calls"]
    else:
        assert result["output"] == "Four."
        assert [m.tool_call_id for m in restored.messages if m.role == "tool"] == [
            "one"
        ]


class _Desktop(_Calculator):
    def __init__(self) -> None:
        super().__init__()
        self.metadata.name = "computer"
        self.running = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = asyncio.Event()
        self.subscriptions = 0

    async def desktop_frames(self) -> AsyncGenerator[ImageInput, None]:
        self.subscriptions += 1
        try:
            await self.running.wait()
            for tick in range(20):
                yield ImageInput(bytes([tick]), "image/jpeg", tick * 200)
            await asyncio.Event().wait()
        finally:
            self.closed.set()

    async def run_json_async(self, args: dict[str, Any]) -> dict[str, Any]:
        self.running.set()
        await self.release.wait()
        return await super().run_json_async(args)


def _desktop_service(
    tool: _Calculator, model: Any, llm: Any, pattern: str = "react"
) -> AgentService:
    llm.model_name = "chat"
    return AgentService(
        name="desktop",
        id="desktop",
        pattern=pattern,
        llm=llm,
        tools=[tool],
        desktop_duplex_model=model,
        enable_default_tools=False,
        enable_workspace=False,
        memory_enabled=False,
        skills_enabled=False,
        user_interaction_enabled=False,
        agent_tool_choice="auto",
    )


@pytest.mark.asyncio
async def test_desktop_service_feeds_latest_frame_during_tool_and_closes() -> None:
    tool = _Desktop()
    llm = _ScriptedLLM([], supports_forced_tool_choice=False)

    class Native:
        async def stream(
            self, inputs: AsyncIterator[InputEvent], config: SessionConfig
        ) -> AsyncGenerator[OutputEvent, None]:
            assert isinstance(await anext(inputs), Generate)
            yield ToolCall("work", "computer", {"expression": "1"})
            preview = await anext(inputs)
            assert isinstance(preview, ImageInput)
            assert preview.data == bytes([19]) and preview.timestamp_ms >= 3800
            assert preview.frame_id is None
            tool.release.set()
            result = await anext(inputs)
            assert isinstance(result, ToolResult) and result.call_id == "work"
            yield ResponseCompleted("answer", "Done.")

    service = _desktop_service(tool, Native(), llm)
    result = await asyncio.wait_for(service.execute_task("Look at the screen."), 8)
    assert result["success"], result
    assert tool.closed.is_set() and tool.subscriptions == 1
    assert len(tool.calls) == 1 and not llm.calls


@pytest.mark.parametrize("mode", ["react", "auto"])
def test_desktop_selection_needs_both_capabilities(mode: str) -> None:
    llm = _ScriptedLLM([], supports_forced_tool_choice=False)
    native = AsyncMock()
    for tool, model, expected in [
        (_Desktop(), None, False),
        (_Calculator(), native, False),
        (_Desktop(), native, True),
    ]:
        service = _desktop_service(tool, model, llm, mode)
        pattern, _ = service._build_execution_adapter()._build_pattern()
        child = pattern.react_pattern if mode == "auto" else pattern
        assert child.use_duplex_loop is expected
        if expected:
            assert child.duplex_options.model is native
            assert "desktop_frames" not in json.dumps(child.get_state())
    llm.desktop_duplex_model = native
    service = _desktop_service(_Desktop(), None, llm, mode)
    pattern, _ = service._build_execution_adapter()._build_pattern()
    child = pattern.react_pattern if mode == "auto" else pattern
    assert child.duplex_options.model is native


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["missing", "startup", "active", "resume"])
async def test_desktop_fallback_is_only_for_new_unstarted_sessions(mode: str) -> None:
    class Unavailable:
        async def stream(
            self, inputs: AsyncIterator[InputEvent], config: SessionConfig
        ) -> AsyncGenerator[OutputEvent, None]:
            if mode == "active":
                await anext(inputs)
            raise ConnectionError("native offline")
            yield ResponseCompleted("unreachable", "unreachable")

    llm = _ScriptedLLM([{"content": "chat answer"}], supports_forced_tool_choice=False)
    tool = _Desktop()
    service = _desktop_service(tool, None if mode == "missing" else Unavailable(), llm)
    pattern, _ = service._build_execution_adapter()._build_pattern()
    ctx = ExecutionContext(execution_id="fallback")
    ctx.add_user_message("Look at the screen.")
    if mode == "resume":
        pattern.load_state(pattern.get_state())
    if mode in {"active", "resume"}:
        with pytest.raises((ConnectionError, DuplexStartupError)):
            await pattern.run(context=ctx, tools=[tool], llm=llm)
        assert not llm.calls
    else:
        result = await pattern.run(context=ctx, tools=[tool], llm=llm)
        assert result["output"] == "chat answer"
        assert len(llm.calls) == 1 and not tool.subscriptions
        assert "execution_mode" not in pattern.get_state()
