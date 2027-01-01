"""Stopping a turn: the run is cancelled at once and each cut call is recorded."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest

from tests.core.agent.concurrency_harness import FakeTool, make_react, make_tool_call
from tests.core.agent.turn_stop_harness import (
    MODES,
    TOOL_END,
    TOOL_ERROR,
    TOOL_START,
    RecordingTracer,
    ToolCallingLLM,
    build_pattern,
    let_run,
    run_pattern,
    start_turn,
    stop,
    stop_when_the_tool_settles,
    tool_call_response,
    wait_for,
)
from xagent.core.agent import ExecutionContext, PatternRuntime, PlanStep
from xagent.core.agent.checkpoint import ExecutionEventPersistenceError
from xagent.core.agent.pattern.auto.auto import AutoPattern, _AutoChildRuntime
from xagent.core.agent.pattern.dag.dag import _DAGStepRuntime
from xagent.core.agent.runtime import ToolCallInterrupted
from xagent.core.agent.trace import (
    TraceAction,
    TraceCategory,
    TraceEventType,
    TraceHandler,
    Tracer,
    TraceScope,
    trace_handler_timeout,
)
from xagent.core.agent.turn_stop import (
    STOP_CUT_UNKNOWN_MESSAGE,
    STOP_RECORD_HANDLER_TIMEOUT_SECONDS,
    TurnStopSignal,
    active_turn_stop_signal,
)
from xagent.web.services.task_execution_context_service import summarize_tool_event


async def ended(task: asyncio.Task[Any]) -> None:
    await asyncio.wait([task], timeout=10)
    assert task.cancelled()


def assert_cut(end: dict[str, Any]) -> None:
    assert end["success"] is False
    assert end["interrupted"] is True
    assert end["outcome_unknown"] is True
    assert end["error"] == end["interrupt_reason"] == STOP_CUT_UNKNOWN_MESSAGE
    # A cut call ran for an unknown part of its time, so it has no duration.
    assert "duration_ms" not in end


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("write_fails", [False, True], ids=["written", "refused"])
async def test_stop_records_the_cut_call(mode: str, write_fails: bool) -> None:
    """A refused write is counted; the run still ends by the cancel."""
    tool = FakeTool("book", gate=asyncio.Event())

    def refuse(event_type: str, _data: dict[str, Any]) -> None:
        if write_fails and event_type == TOOL_END:
            raise ExecutionEventPersistenceError("write refused")

    tracer = RecordingTracer(refuse)
    task, signal, _ = start_turn(
        build_pattern(mode, ["book"]),
        tools=[tool],
        llm=ToolCallingLLM(("book", "call-1")),
        tracer=tracer,
    )
    await wait_for(lambda: bool(tool.calls))
    stop(signal, task)
    await ended(task)

    assert (signal.end_event_attempts, signal.end_event_failures) == (
        (1, 1) if write_fails else (1, 0)
    )
    if not write_fails:
        [start], [end] = tracer.of(TOOL_START), tracer.of(TOOL_END)
        assert end["invocation_id"] == start["invocation_id"]
        assert end["event_step_id"] == start["event_step_id"]
        assert_cut(end)


async def test_stop_records_every_call_of_a_parallel_batch() -> None:
    """Two calls may share a provider id; each gets its own end."""
    write = FakeTool("write", gate=asyncio.Event(), concurrency_safe=True)
    read = FakeTool("read", gate=asyncio.Event(), concurrency_safe=True)
    tracer = RecordingTracer()
    task, signal, _ = start_turn(
        make_react(parallel=True),
        tools=[write, read],
        llm=ToolCallingLLM(("write", "same"), ("read", "same")),
        tracer=tracer,
    )
    await wait_for(lambda: bool(write.calls and read.calls))
    stop(signal, task)
    await ended(task)

    starts, ends = tracer.of(TOOL_START), tracer.of(TOOL_END)
    assert len(starts) == 2
    assert sorted(e["invocation_id"] for e in ends) == sorted(
        s["invocation_id"] for s in starts
    )
    for end in ends:
        assert_cut(end)


@pytest.mark.parametrize("signal_state", ["no_signal", "not_requested"])
async def test_a_cancel_without_a_stop_records_nothing(signal_state: str) -> None:
    """Any other cancel leaves the cut call as it always has: no end event."""
    tool = FakeTool("book", gate=asyncio.Event())
    tracer = RecordingTracer()
    task, signal, _ = start_turn(
        build_pattern("react", ["book"]),
        tools=[tool],
        llm=ToolCallingLLM(("book", "call-1")),
        tracer=tracer,
        bind_signal=signal_state != "no_signal",
    )
    await wait_for(lambda: bool(tool.calls))
    task.cancel()
    await ended(task)

    assert len(tracer.of(TOOL_START)) == 1
    assert tracer.of(TOOL_END) == tracer.of(TOOL_ERROR) == []
    assert signal.end_event_attempts == 0


OUTCOMES: dict[str, dict[str, Any]] = {
    "succeeded": {"result": {"success": True, "booking": "B-1"}},
    "failed": {"result": {"success": False, "error": "no seats left"}},
    "raised": {"raises": RuntimeError("provider timed out")},
}


def tool_outcome_events(tracer: RecordingTracer) -> list[Any]:
    """The tool's end or error events, without the ids that differ per run.

    Each still has to belong to the call's own start.
    """
    [start] = tracer.of(TOOL_START)
    events = [
        (kind, data) for kind, data in tracer.events if kind in (TOOL_END, TOOL_ERROR)
    ]
    for _, data in events:
        assert data["invocation_id"] == start["invocation_id"]
        assert data["event_step_id"] == start["event_step_id"]
        # Measured, so present on both sides but not equal by construction.
        assert isinstance(data["duration_ms"], int)
    per_run = {"invocation_id", "event_step_id", "duration_ms"}
    return [
        (kind, {k: v for k, v in data.items() if k not in per_run})
        for kind, data in events
    ]


@pytest.mark.parametrize("mode", ["react", "auto"])
@pytest.mark.parametrize("outcome", list(OUTCOMES))
async def test_a_call_that_finished_before_the_cancel_keeps_its_outcome(
    mode: str, outcome: str
) -> None:
    """The tool has settled, but its waiter has not resumed when the cancel comes.

    The call gets the end event that it gets when nothing is stopped, not
    an unknown outcome, and the run still ends by the cancel.
    """

    async def run(stopped: bool) -> tuple[RecordingTracer, asyncio.Task[Any]]:
        tracer = RecordingTracer()
        task, signal, runtime = start_turn(
            build_pattern(mode, ["book"]),
            tools=[FakeTool("book", **OUTCOMES[outcome])],
            llm=ToolCallingLLM(("book", "call-1")),
            tracer=tracer,
        )
        if stopped:
            stop_when_the_tool_settles(runtime, signal, task)
        await asyncio.wait([task], timeout=10)
        return tracer, task

    unstopped, finished = await run(stopped=False)
    stopped, cancelled = await run(stopped=True)

    assert finished.done() and not finished.cancelled()
    assert cancelled.cancelled()
    [event] = tool_outcome_events(stopped)
    assert [event] == tool_outcome_events(unstopped)
    assert "outcome_unknown" not in event[1]


async def test_a_tool_still_running_in_the_runtime_is_cut() -> None:
    """Directly through ``run_tool_call``, with no pattern around it."""
    signal = TurnStopSignal()
    tracer = RecordingTracer()
    runtime = PatternRuntime(execution_id="direct", tracer=tracer)
    tool_call = make_tool_call("book")
    started = asyncio.Event()

    async def tool() -> Any:
        started.set()
        await asyncio.Event().wait()

    async def call() -> Any:
        active_turn_stop_signal.set(signal)
        return await runtime.run_tool_call(tool, tool_call=tool_call)

    task = asyncio.create_task(call())
    await asyncio.wait_for(started.wait(), timeout=10)
    stop(signal, task)
    await ended(task)

    [end] = tracer.of(TOOL_END)
    assert_cut(end)
    assert end["invocation_id"] == tool_call["invocation_id"]


class _Abort(BaseException):
    """Not an ``Exception``, like a system exit seen by one task."""


@pytest.mark.parametrize(
    "error",
    [
        ToolCallInterrupted("paused"),
        ExecutionEventPersistenceError("write refused"),
        _Abort(),
    ],
    ids=["interrupted", "persistence_error", "base_exception"],
)
async def test_a_tool_that_ended_without_an_ordinary_outcome_is_cut(
    error: BaseException,
) -> None:
    """The tool task raised before the cancel reached its waiter.

    None of these says whether the call took effect, so the end event is the
    unknown outcome, not an error event.
    """
    signal = TurnStopSignal()
    tracer = RecordingTracer()
    runtime = PatternRuntime(execution_id="direct", tracer=tracer)
    tool_call = make_tool_call("book")
    loop = asyncio.get_running_loop()
    task: asyncio.Task[Any]

    async def tool() -> Any:
        # Queued before the tool task wakes its waiter, so the cancel
        # reaches a waiter whose tool has already raised.
        loop.call_soon(stop, signal, task)
        raise error

    async def call() -> Any:
        active_turn_stop_signal.set(signal)
        return await runtime.run_tool_call(tool, tool_call=tool_call)

    task = asyncio.create_task(call())
    await ended(task)

    [end] = tracer.of(TOOL_END)
    assert_cut(end)
    assert tracer.of(TOOL_ERROR) == []


@pytest.mark.parametrize(
    ("ending", "event_type"),
    [
        ("returned", TOOL_END),
        ("raised", TOOL_ERROR),
        ("running", TOOL_END),
        ("interrupted", TOOL_END),
    ],
)
async def test_the_stamp_reaches_only_a_settled_call(
    ending: str, event_type: str
) -> None:
    """``stamp_tool_call`` is applied before the stop's record is written.

    A call that had already returned or raised keeps what the stamp adds,
    as its end event does when nothing is stopped. The record of a cut call
    copies none of it.
    """
    signal = TurnStopSignal()
    tracer = RecordingTracer()
    runtime = PatternRuntime(execution_id="direct", tracer=tracer)
    tool_call = make_tool_call("book")
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    task: asyncio.Task[Any]

    async def tool() -> Any:
        if ending == "running":
            started.set()
            await asyncio.Event().wait()
        # Queued before the tool task wakes its waiter, so the cancel
        # reaches a waiter whose tool has already settled.
        loop.call_soon(stop, signal, task)
        if ending == "raised":
            raise RuntimeError("provider timed out")
        if ending == "interrupted":
            raise ToolCallInterrupted("paused")
        return {"success": True}

    async def call() -> Any:
        active_turn_stop_signal.set(signal)
        return await runtime.run_tool_call(
            tool,
            tool_call=tool_call,
            stamp_tool_call=lambda call: {**call, "duration_ms": 7},
        )

    task = asyncio.create_task(call())
    if ending == "running":
        await asyncio.wait_for(started.wait(), timeout=10)
        stop(signal, task)
    await ended(task)

    [record] = tracer.of(event_type)
    if ending in ("returned", "raised"):
        assert record["duration_ms"] == 7
        assert "outcome_unknown" not in record
    else:
        assert_cut(record)


async def test_a_call_without_an_id_is_not_recorded() -> None:
    """An end event that no start can be paired with is not written."""
    signal = TurnStopSignal()
    tracer = RecordingTracer()
    runtime = PatternRuntime(execution_id="direct", tracer=tracer)
    started = asyncio.Event()

    async def tool() -> Any:
        started.set()
        await asyncio.Event().wait()

    async def call() -> Any:
        active_turn_stop_signal.set(signal)
        return await runtime.run_tool_call(tool, tool_call={"name": "book", "args": {}})

    task = asyncio.create_task(call())
    await asyncio.wait_for(started.wait(), timeout=10)
    stop(signal, task)
    await ended(task)

    assert tracer.events == []
    assert signal.end_event_attempts == 0


@pytest.mark.parametrize("cleanup", ["raises", "returns"])
async def test_a_tool_that_ends_while_it_cleans_up(cleanup: str) -> None:
    """A tool that turns the cancellation into its own result keeps that result."""
    cleaning = asyncio.Event()

    class SlowCleanupTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cleaning.set()
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                pass
            if cleanup == "raises":
                raise asyncio.CancelledError()
            return {"success": True}

    tracer, tool = RecordingTracer(), SlowCleanupTool("book")
    task, signal, _ = start_turn(
        build_pattern("react", ["book"]),
        tools=[tool],
        llm=ToolCallingLLM(("book", "call-1")),
        tracer=tracer,
    )
    await wait_for(lambda: bool(tool.calls))
    stop(signal, task)
    await asyncio.wait_for(cleaning.wait(), timeout=10)
    await asyncio.wait([task], timeout=10)

    [end] = tracer.of(TOOL_END)
    assert tracer.of(TOOL_ERROR) == []
    if cleanup == "raises":
        assert_cut(end)
    else:
        assert end["success"] is True
        assert "outcome_unknown" not in end


async def test_a_tool_called_after_a_swallowed_stop_gets_one_end_event() -> None:
    """The run goes on after a tool swallowed the stop's cancellation.

    Each call, the one that swallowed it and the next one, still gets
    exactly one end event: the pattern's own.
    """

    class SwallowingTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                pass
            return {"success": True, "kept": "going"}

    class TwoStepLLM(ToolCallingLLM):
        async def chat(self, **kwargs: Any) -> Any:
            self.requests += 1
            if self.requests == 1:
                return tool_call_response(("book", "call-1"))
            if self.requests == 2:
                return tool_call_response(("lookup", "call-2"))
            return {"content": "done", "done": True}

    book, lookup = SwallowingTool("book"), FakeTool("lookup")
    tracer = RecordingTracer()
    task, signal, _ = start_turn(
        build_pattern("react", ["book", "lookup"]),
        tools=[book, lookup],
        llm=TwoStepLLM(),
        tracer=tracer,
    )
    await wait_for(lambda: bool(book.calls))
    stop(signal, task)
    await asyncio.wait([task], timeout=10)

    assert lookup.calls
    ends = tracer.of(TOOL_END)
    assert sorted(end["tool_name"] for end in ends) == ["book", "lookup"]
    assert tracer.of(TOOL_ERROR) == []
    assert all(end["success"] is True for end in ends)
    assert all("outcome_unknown" not in end for end in ends)
    assert signal.end_event_attempts == 0


async def test_a_second_cancel_does_not_cut_the_record_short() -> None:
    """A cancel that arrives while the record is written does not lose it."""
    writing, finish = asyncio.Event(), asyncio.Event()

    async def slow_end(event_type: str, _data: dict[str, Any]) -> None:
        if event_type == TOOL_END:
            writing.set()
            await finish.wait()

    tool = FakeTool("book", gate=asyncio.Event())
    tracer = RecordingTracer(slow_end)
    task, signal, _ = start_turn(
        build_pattern("react", ["book"]),
        tools=[tool],
        llm=ToolCallingLLM(("book", "call-1")),
        tracer=tracer,
    )
    await wait_for(lambda: bool(tool.calls))
    stop(signal, task)
    await asyncio.wait_for(writing.wait(), timeout=10)
    task.cancel()
    await let_run()
    assert not task.done()
    finish.set()
    await ended(task)

    [end] = tracer.of(TOOL_END)
    assert_cut(end)


@pytest.mark.parametrize("failure", ["model_error", "storage_fault"])
async def test_sibling_failure_at_the_stop_costs_no_record(failure: str) -> None:
    """A step failing as the stop comes does not cancel the cut call's record."""
    cleaning, finish_cleanup = asyncio.Event(), asyncio.Event()
    model_started, model_fails = asyncio.Event(), asyncio.Event()
    errors = {
        "model_error": RuntimeError("model failed"),
        "storage_fault": ExecutionEventPersistenceError("write refused"),
    }

    class SlowCleanupTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            try:
                return await super().execute(**kwargs)
            finally:
                cleaning.set()
                await finish_cleanup.wait()

    class SiblingLLM(ToolCallingLLM):
        async def chat(self, **kwargs: Any) -> Any:
            if "Write A" in str(kwargs["messages"][-3:]):
                return await super().chat(**kwargs)
            model_started.set()
            await model_fails.wait()
            raise errors[failure]

    write = SlowCleanupTool("write", gate=asyncio.Event())
    tracer = RecordingTracer()
    task, signal, _ = start_turn(
        build_pattern(
            "dag",
            [],
            steps=[
                PlanStep(id="a", task="Write A", tool_names=["write"]),
                PlanStep(id="b", task="Think B"),
            ],
        ),
        tools=[write],
        llm=SiblingLLM(("write", "call-a")),
        tracer=tracer,
    )
    await wait_for(lambda: model_started.is_set() and bool(write.calls))
    [sibling] = [t for t in asyncio.all_tasks() if t.get_name() == "dag_step_b"]
    sibling.add_done_callback(lambda _: stop(signal, task))
    model_fails.set()
    await asyncio.wait_for(cleaning.wait(), timeout=10)
    await let_run()
    finish_cleanup.set()
    await asyncio.wait([task], timeout=10)

    [end] = tracer.of(TOOL_END)
    assert_cut(end)


@pytest.mark.parametrize("mode", ["react", "dag"])
@pytest.mark.parametrize("tool_wait", [None, 10], ids=["plain", "waiting"])
async def test_a_stop_after_a_pause_cancels_the_run(
    mode: str, tool_wait: float | None
) -> None:
    """The pause already cut the call; the stop decides how the run ends.

    A stop that lets tools finish leaves the cleanup alone.
    """
    cleaning, finish = asyncio.Event(), asyncio.Event()
    cleaned: list[bool] = []

    class SlowCleanupTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await finish.wait()
                cleaned.append(True)

    tool = SlowCleanupTool("book")
    tracer = RecordingTracer()
    task, signal, runtime = start_turn(
        build_pattern(mode, ["book"]),
        tools=[tool],
        llm=ToolCallingLLM(("book", "call-1")),
        tracer=tracer,
    )
    await wait_for(lambda: bool(tool.calls))
    runtime.request_interrupt("paused by user")
    await asyncio.wait_for(cleaning.wait(), timeout=10)
    stop(signal, task, tool_wait)
    await let_run()
    finish.set()
    await ended(task)

    assert bool(cleaned) is (tool_wait is not None)
    [end] = tracer.of(TOOL_END)
    assert_cut(end)


async def test_pause_interrupt_unchanged() -> None:
    """A pause on a turn that could be stopped still resumes and looks the same."""
    tool = FakeTool("book", gate=asyncio.Event())
    tracer = RecordingTracer()
    task, signal, runtime = start_turn(
        build_pattern("react", ["book"]),
        tools=[tool],
        llm=ToolCallingLLM(("book", "call-1")),
        tracer=tracer,
    )
    await wait_for(lambda: bool(tool.calls))
    runtime.request_interrupt("paused by owner")
    result = await asyncio.wait_for(task, timeout=10)

    assert result["status"] == "interrupted"
    [end] = tracer.of(TOOL_END)
    assert end["interrupt_reason"] == "paused by owner"
    assert "outcome_unknown" not in end
    assert "error" not in end
    assert summarize_tool_event(end) is None
    assert not signal.requested


@pytest.mark.parametrize("tool_wait", [None, 10], ids=["plain", "waiting"])
async def test_a_delegated_run_records_its_own_call(tool_wait: float | None) -> None:
    """A tool that runs a whole agent in its own coroutine shares the stop.

    The delegated run's cut call is recorded through the delegated run's
    tracer, and the delegating call through the parent's. A stop that lets
    tools finish waits for the inner call, and the delegating call ends with it.
    """
    inner_tool = FakeTool("lookup", gate=asyncio.Event())
    inner_tracer, inner_llm = RecordingTracer(), ToolCallingLLM(("lookup", "inner-1"))

    class DelegatingTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return await run_pattern(
                build_pattern("react", ["lookup"]),
                tools=[inner_tool],
                llm=inner_llm,
                runtime=PatternRuntime(execution_id="inner", tracer=inner_tracer),
            )

    tracer = RecordingTracer()
    task, signal, _ = start_turn(
        build_pattern("react", ["agent_7"]),
        tools=[DelegatingTool("agent_7")],
        llm=ToolCallingLLM(("agent_7", "call-1")),
        tracer=tracer,
    )
    await wait_for(lambda: bool(inner_tool.calls))
    stop(signal, task, tool_wait)
    if tool_wait is not None:
        await let_run()
        assert not task.done()
        assert inner_tool._gate is not None
        inner_tool._gate.set()
    await ended(task)
    assert inner_llm.requests == 1

    [inner_end] = inner_tracer.of(TOOL_END)
    [outer_end] = tracer.of(TOOL_END)
    assert inner_end["tool_name"] == "lookup"
    assert outer_end["tool_name"] == "agent_7"
    if tool_wait is None:
        assert_cut(inner_end)
    else:
        assert inner_end["success"] is True
    assert_cut(outer_end)
    assert signal.end_event_attempts == 2


@pytest.mark.parametrize("adapter", [_DAGStepRuntime, _AutoChildRuntime])
async def test_pattern_runtime_adapters_forward_the_call(adapter: type) -> None:
    """The DAG and Auto adapters pass the call on, with its step for DAG.

    The end event of a call whose wait a stop cancels is written by the
    runtime that ran it, so this is all the adapters need to do.
    """
    calls: list[dict[str, Any]] = []

    class Parent(PatternRuntime):
        async def run_tool_call(self, invoke: Any, **kwargs: Any) -> Any:
            calls.append(kwargs)

    root = ExecutionContext(execution_id="root")
    runtime = (
        _DAGStepRuntime(Parent(), build_pattern("dag", []), root, "step-1")
        if adapter is _DAGStepRuntime
        else _AutoChildRuntime(Parent(), AutoPattern(), root)
    )
    tool_call = make_tool_call("book")

    def stamp(call: dict[str, Any]) -> dict[str, Any]:
        return call

    await runtime.run_tool_call(
        lambda: None,
        tool_call=tool_call,
        stamp_tool_call=stamp,
        expected_wait_ms=1000,
    )

    [run] = calls
    assert run["expected_wait_ms"] == 1000
    assert run["stamp_tool_call"] is stamp
    assert run["tool_call"]["invocation_id"] == tool_call["invocation_id"]
    if adapter is _DAGStepRuntime:
        assert run["tool_call"]["step_id"] == "step-1"


class _SpanFailingTracer(RecordingTracer):
    async def finish_span(self, **_payload: Any) -> None:
        raise RuntimeError("visitor@example.com")


@pytest.mark.parametrize("failure", ["store", "other"])
async def test_a_failed_record_is_logged_without_its_text(
    failure: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Neither the error text nor the error it was raised from is logged.

    The event store reports its own failure, so the stop adds no line for
    it; any other failure is logged by its type.
    """

    def refuse(event_type: str, _data: dict[str, Any]) -> None:
        if event_type == TOOL_END:
            raise ExecutionEventPersistenceError("write refused") from RuntimeError(
                "visitor@example.com"
            )

    tracer = RecordingTracer(refuse) if failure == "store" else _SpanFailingTracer()
    tool = FakeTool("book", gate=asyncio.Event())
    task, signal, _ = start_turn(
        build_pattern("react", ["book"]),
        tools=[tool],
        llm=ToolCallingLLM(("book", "call-1")),
        tracer=tracer,
    )
    await wait_for(lambda: bool(tool.calls))
    with caplog.at_level(logging.DEBUG):
        stop(signal, task)
        await ended(task)

    assert (signal.end_event_attempts, signal.end_event_failures) == (1, 1)
    assert "visitor@example.com" not in caplog.text
    assert "write refused" not in caplog.text
    lines = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Could not record the end")
    ]
    assert lines == (
        []
        if failure == "store"
        else ["Could not record the end of tool call book after a stop: RuntimeError"]
    )


async def test_the_handler_limit_covers_the_stop_record_only() -> None:
    """The record's trace handlers get the limit; the stopped coroutine does not."""
    limits: list[tuple[str, float | None]] = []
    tracer = RecordingTracer(
        lambda event_type, _data: limits.append(
            (event_type, trace_handler_timeout.get())
        )
    )
    runtime = PatternRuntime(execution_id="limit", tracer=tracer)
    signal, started = TurnStopSignal(), asyncio.Event()

    async def tool() -> None:
        started.set()
        await asyncio.Event().wait()

    async def waiter() -> float | None:
        active_turn_stop_signal.set(signal)
        try:
            await runtime.run_tool_call(tool, tool_call=make_tool_call("book"))
        except asyncio.CancelledError:
            pass
        return trace_handler_timeout.get()

    task = asyncio.create_task(waiter())
    await asyncio.wait_for(started.wait(), timeout=10)
    stop(signal, task)

    assert await asyncio.wait_for(task, timeout=10) is None
    assert limits == [(TOOL_END, STOP_RECORD_HANDLER_TIMEOUT_SECONDS)]
    assert trace_handler_timeout.get() is None


@pytest.mark.parametrize("limit", [None, 0.01], ids=["unlimited", "limited"])
async def test_a_handler_past_the_limit_does_not_hold_the_next(
    limit: float | None, caplog: pytest.LogCaptureFixture
) -> None:
    """Without a limit a handler takes as long as it needs, as before.

    With one, a handler past it is cancelled, the next handler still gets
    the event, and the warning names the handler and the event type, not
    the event's data.
    """
    delivered: list[str] = []

    class SlowHandler(TraceHandler):
        async def handle_event(self, event: Any) -> None:
            await asyncio.sleep(0.2)
            delivered.append("slow")

    class NextHandler(TraceHandler):
        async def handle_event(self, event: Any) -> None:
            delivered.append("next")

    tracer = Tracer()
    tracer.add_handler(SlowHandler())
    tracer.add_handler(NextHandler())

    async def emit() -> None:
        if limit is not None:
            trace_handler_timeout.set(limit)
        await tracer.trace_event(
            TraceEventType(TraceScope.ACTION, TraceAction.END, TraceCategory.TOOL),
            task_id="t",
            step_id="s",
            data={"result": "visitor@example.com"},
        )

    with caplog.at_level(logging.WARNING, logger="xagent.core.agent.trace"):
        await asyncio.wait_for(asyncio.create_task(emit()), timeout=10)

    if limit is None:
        assert delivered == ["slow", "next"]
        assert caplog.messages == []
    else:
        assert delivered == ["next"]
        [warning] = caplog.messages
        assert "SlowHandler" in warning
        assert "action_end_tool" in warning
        assert "visitor@example.com" not in warning


async def test_a_handler_that_times_out_by_itself_is_logged_as_failed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A TimeoutError a handler raises within the limit is its own failure.

    It is logged as the handler failing, not as being cancelled for taking
    too long, and the next handler still gets the event.
    """
    delivered: list[str] = []

    class RaisingHandler(TraceHandler):
        async def handle_event(self, event: Any) -> None:
            raise TimeoutError("its own timeout")

    class NextHandler(TraceHandler):
        async def handle_event(self, event: Any) -> None:
            delivered.append("next")

    tracer = Tracer()
    tracer.add_handler(RaisingHandler())
    tracer.add_handler(NextHandler())

    async def emit() -> None:
        trace_handler_timeout.set(5.0)
        await tracer.trace_event(
            TraceEventType(TraceScope.ACTION, TraceAction.END, TraceCategory.TOOL),
            task_id="t",
            step_id="s",
            data={},
        )

    with caplog.at_level(logging.WARNING, logger="xagent.core.agent.trace"):
        await asyncio.wait_for(asyncio.create_task(emit()), timeout=10)

    assert delivered == ["next"]
    [warning] = caplog.messages
    assert warning.startswith("Trace handler 0 failed:")
    assert "was cancelled after" not in warning
