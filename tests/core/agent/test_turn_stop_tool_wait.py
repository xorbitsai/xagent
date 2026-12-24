"""A stop that lets running tools finish: which calls it waits for, and how long."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests.core.agent.concurrency_harness import FakeTool, make_react, make_tool_call
from tests.core.agent.turn_stop_harness import (
    MODES,
    TOOL_END,
    TOOL_ERROR,
    RecordingTracer,
    ToolCallingLLM,
    build_pattern,
    let_run,
    start_turn,
    stop,
    wait_for,
)
from xagent.core.agent import PatternRuntime, PlanStep, inference_diagnostics
from xagent.core.agent.turn_stop import (
    STOP_CUT_READ_ONLY_MESSAGE,
    STOP_CUT_UNKNOWN_MESSAGE,
    TurnStopSignal,
    active_turn_stop_signal,
)
from xagent.core.tools.adapters.vibe.base import ToolMetadata
from xagent.core.tools.adapters.vibe.output_filter_wrapper import (
    OutputFilteredToolWrapper,
)

OUTCOMES: dict[str, dict[str, Any]] = {
    "succeeded": {"result": {"success": True, "booking": "B-1"}},
    "failed": {"result": {"success": False, "error": "no seats left"}},
    "raised": {"raises": RuntimeError("provider timed out")},
    "needs_user": {"result": {"status": "waiting_for_user", "message": "Sign in"}},
}


def cut_reason(end: dict[str, Any]) -> tuple[bool, str]:
    assert end["success"] is False
    assert end["interrupted"] is True
    assert end["error"] == end["interrupt_reason"]
    return end["outcome_unknown"], end["error"]


CUT_UNKNOWN = (True, STOP_CUT_UNKNOWN_MESSAGE)
CUT_READ_ONLY = (False, STOP_CUT_READ_ONLY_MESSAGE)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("outcome", list(OUTCOMES))
async def test_a_running_tool_finishes_and_nothing_follows(
    monkeypatch: pytest.MonkeyPatch, mode: str, outcome: str
) -> None:
    """The call ends as it would without a stop, and the run ends with it.

    No model request, tool call or message follows the result.
    """

    sample = MagicMock(done=False)
    monkeypatch.setattr(
        inference_diagnostics,
        "start",
        lambda stage: sample if stage == "tool" else None,
    )

    async def run(stopped: bool) -> tuple[list[Any], asyncio.Task[Any], Any, Any]:
        tracer = RecordingTracer()
        llm = ToolCallingLLM(("book", "call-1"), ("next", "call-2"))
        gate = asyncio.Event()
        tool = FakeTool("book", gate=gate, **OUTCOMES[outcome])
        queued = FakeTool("next")
        task, signal, runtime = start_turn(
            build_pattern(mode, ["book", "next"]),
            tools=[tool, queued],
            llm=llm,
            tracer=tracer,
        )
        await wait_for(lambda: bool(tool.calls))
        if stopped:
            stop(signal, task, tool_wait_seconds=10)
            await asyncio.sleep(0.05)
            assert not task.done()
        gate.set()
        await asyncio.wait([task], timeout=10)
        events = [
            (kind, data)
            for kind, data in tracer.events
            if kind in (TOOL_END, TOOL_ERROR)
        ]
        assert bool(queued.calls) is (not stopped and outcome != "needs_user")
        return events, task, llm, runtime

    [(plain_kind, plain), *_], _, _, _ = await run(stopped=False)
    sample.reset_mock()
    [(kind, end)], task, llm, runtime = await run(stopped=True)

    assert task.cancelled()
    assert llm.requests == 1
    assert runtime.outbound_messages == []
    status = "error" if outcome == "raised" else "ok"
    sample.finish.assert_called_once_with(status=status)
    if outcome != "needs_user":
        # The time the tool took, including the part after the stop.
        assert end["duration_ms"] >= 50
    # Only a call without a usable result says that it ended during the stop.
    marked = {"succeeded": {}, "needs_user": {"during_stop": True}}.get(
        outcome, {"during_stop": True, "tool_params": {}}
    )
    per_run = {"invocation_id", "event_step_id", "duration_ms"}
    assert kind == plain_kind
    assert {k: v for k, v in end.items() if k not in per_run} == {
        **{k: v for k, v in plain.items() if k not in per_run},
        **marked,
    }


@pytest.mark.parametrize("on_cut", ["raises", "returns"])
async def test_the_wait_ends_for_the_whole_turn_at_once(on_cut: str) -> None:
    """Two calls share one end of the wait, and no further stop or cancel moves it.

    A tool that answers the cut with a result keeps that result, and the run
    still ends by the cancel.
    """
    cut_at: list[float] = []

    class StuckTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cut_at.append(time.monotonic())
                if on_cut == "raises":
                    raise
            return {"success": True}

    tools = [StuckTool(name, concurrency_safe=True) for name in ("first", "second")]
    tracer, llm = RecordingTracer(), ToolCallingLLM(("first", "a"), ("second", "b"))
    task, signal, _ = start_turn(
        make_react(parallel=True), tools=tools, llm=llm, tracer=tracer
    )
    await wait_for(lambda: all(tool.calls for tool in tools))
    stopped_at = time.monotonic()
    stop(signal, task, tool_wait_seconds=0.2)
    for _ in range(3):
        await asyncio.sleep(0.03)
        signal.request(tool_wait_seconds=30)
        task.cancel()
    await asyncio.wait([task], timeout=10)

    assert task.cancelled()
    assert llm.requests == 1
    assert len(cut_at) == 2
    assert all(0.19 <= at - stopped_at < 0.35 for at in cut_at)
    ends = tracer.of(TOOL_END)
    if on_cut == "raises":
        assert [cut_reason(end) for end in ends] == [CUT_UNKNOWN] * 2
    else:
        assert [end["success"] for end in ends] == [True, True]


async def test_a_read_only_call_does_not_wait_with_its_batch() -> None:
    """The pattern hands each call's own tool to the runtime."""
    gate = asyncio.Event()
    write = FakeTool("write", gate=gate, concurrency_safe=True)
    read = FakeTool("read", gate=asyncio.Event(), read_only=True)
    tracer = RecordingTracer()
    task, signal, _ = start_turn(
        make_react(parallel=True),
        tools=[write, read],
        llm=ToolCallingLLM(("write", "a"), ("read", "b")),
        tracer=tracer,
    )
    await wait_for(lambda: bool(write.calls and read.calls))
    stop(signal, task, tool_wait_seconds=10)
    await wait_for(lambda: bool(tracer.of(TOOL_END)))
    [read_end] = tracer.of(TOOL_END)
    assert read_end["tool_name"] == "read"
    assert cut_reason(read_end) == CUT_READ_ONLY
    assert not task.done()

    gate.set()
    await asyncio.wait([task], timeout=10)
    assert task.cancelled()
    assert tracer.of(TOOL_END)[1]["success"] is True


@pytest.mark.parametrize("read_only", [True, False])
async def test_a_call_that_a_pause_had_cut_is_recorded_the_same(
    read_only: bool,
) -> None:
    """The next turn has to know how the call ended, whatever cut it first."""
    cleaning, finish = asyncio.Event(), asyncio.Event()

    class CleaningTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            try:
                return await super().execute(**kwargs)
            finally:
                cleaning.set()
                await finish.wait()
                if not read_only:
                    raise RuntimeError("cleanup failed")

    tool = CleaningTool("book", gate=asyncio.Event(), read_only=read_only)
    tracer = RecordingTracer()
    task, signal, runtime = start_turn(
        make_react(), tools=[tool], llm=ToolCallingLLM(("book", "a")), tracer=tracer
    )
    await wait_for(lambda: bool(tool.calls))
    runtime.request_interrupt("paused by user")
    await asyncio.wait_for(cleaning.wait(), timeout=10)
    stop(signal, task, tool_wait_seconds=10)
    finish.set()
    await asyncio.wait([task], timeout=10)

    assert task.cancelled()
    if read_only:
        [end] = tracer.of(TOOL_END)
        assert cut_reason(end) == CUT_READ_ONLY
    else:
        [end] = tracer.of(TOOL_ERROR)
        assert end["during_stop"] is True


async def test_a_failed_cleanup_keeps_the_error_it_came_from() -> None:
    """Handing the cancellation on adds nothing to the tool's own error chain."""

    async def tool() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            try:
                raise ValueError("connection lost")
            except ValueError:
                raise RuntimeError("cleanup failed")  # noqa: B904

    task = asyncio.create_task(PatternRuntime().run_tool_call(tool))
    await let_run()
    task.cancel()
    with pytest.raises(RuntimeError, match="cleanup failed") as raised:
        await task
    assert isinstance(raised.value.__context__, ValueError)


class _UnreadableTool:
    @property
    def metadata(self) -> Any:
        raise RuntimeError("no metadata")


def _tool(**declared: Any) -> Any:
    target: Any = SimpleNamespace(metadata=ToolMetadata(name="book", **declared))
    return OutputFilteredToolWrapper(target, 100, 100, 5)


CALLS: dict[str, tuple[str, Any, bool, tuple[bool, str]]] = {
    "undeclared": ("book", _tool(), True, CUT_UNKNOWN),
    "unmatched": ("book", None, True, CUT_UNKNOWN),
    "unreadable": ("book", _UnreadableTool(), True, CUT_UNKNOWN),
    "remote_undeclared": (
        "book",
        _tool(mcp_write_hint="undeclared"),
        True,
        CUT_UNKNOWN,
    ),
    "remote_read_only": (
        "book",
        _tool(mcp_write_hint="read_only"),
        False,
        CUT_UNKNOWN,
    ),
    "read_only": ("book", _tool(read_only=True), False, CUT_READ_ONLY),
    "delegation": ("agent_7", _tool(), False, CUT_UNKNOWN),
    "agent_management": ("create_agent", _tool(), True, CUT_UNKNOWN),
}


@pytest.mark.parametrize(("name", "tool", "waits", "cut"), CALLS.values(), ids=CALLS)
@pytest.mark.parametrize("stop_waits", [True, False], ids=["waiting", "plain"])
async def test_a_stop_waits_only_for_a_call_that_may_write(
    caplog: pytest.LogCaptureFixture,
    name: str,
    tool: Any,
    waits: bool,
    cut: tuple[bool, str],
    stop_waits: bool,
) -> None:
    """A stop that waits for nothing cuts and records every call the same way.

    It reads no declaration either.
    """
    signal, tracer = TurnStopSignal(), RecordingTracer()
    runtime = PatternRuntime(execution_id="direct", tracer=tracer)
    started = asyncio.Event()

    async def invoke() -> None:
        started.set()
        await asyncio.Event().wait()

    async def call() -> None:
        active_turn_stop_signal.set(signal)
        await runtime.run_tool_call(invoke, tool_call=make_tool_call(name), tool=tool)

    task = asyncio.create_task(call())
    await asyncio.wait_for(started.wait(), timeout=10)
    stop(signal, task, tool_wait_seconds=10 if stop_waits else None)
    await let_run()
    assert task.done() is not (waits and stop_waits)

    signal.end_tool_wait()
    await asyncio.wait([task], timeout=10)
    assert task.cancelled()
    [end] = tracer.of(TOOL_END)
    assert cut_reason(end) == (cut if stop_waits else CUT_UNKNOWN)
    unreadable = isinstance(tool, _UnreadableTool)
    assert ("metadata" in caplog.text) is (unreadable and stop_waits)


async def test_a_waiting_step_does_not_keep_its_sibling_running() -> None:
    """Only the running tool goes on: the sibling's model request ends at once."""
    thinking, abandoned = asyncio.Event(), asyncio.Event()

    class SiblingLLM(ToolCallingLLM):
        async def chat(self, **kwargs: Any) -> Any:
            if "Write A" in str(kwargs["messages"][-3:]):
                return await super().chat(**kwargs)
            thinking.set()
            try:
                await asyncio.Event().wait()
            finally:
                abandoned.set()

    write = FakeTool("write", gate=asyncio.Event())
    tracer, llm = RecordingTracer(), SiblingLLM(("write", "call-a"))
    steps = [
        PlanStep(id="a", task="Write A", tool_names=["write"]),
        PlanStep(id="b", task="Think B"),
        PlanStep(id="c", task="After A", dependencies=["a"]),
    ]
    task, signal, _ = start_turn(
        build_pattern("dag", [], steps=steps), tools=[write], llm=llm, tracer=tracer
    )
    await wait_for(lambda: thinking.is_set() and bool(write.calls))
    before_the_stop = len(tracer.events)
    stop(signal, task, tool_wait_seconds=10)
    await let_run()
    assert abandoned.is_set()
    assert not task.done()

    assert write._gate is not None
    write._gate.set()
    await asyncio.wait([task], timeout=10)
    assert task.cancelled()
    assert tracer.of(TOOL_END)[0]["success"] is True
    assert llm.requests == 1
    assert not [kind for kind, _ in tracer.events[before_the_stop:] if "start" in kind]
