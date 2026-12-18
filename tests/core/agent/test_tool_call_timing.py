"""Which finished tool calls report ``duration_ms`` in their trace event."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from tests.core.agent.test_react import SettlementApprovalTool, TraceEventRecorder
from xagent.core.agent import ExecutionContext, ReActPattern
from xagent.core.agent.pattern.auto.auto import _AutoChildRuntime
from xagent.core.agent.pattern.dag.dag import _DAGStepRuntime
from xagent.core.agent.pattern.react import react as react_module
from xagent.core.agent.runtime import PatternRuntime, ToolCallInterrupted
from xagent.core.tools.user_interaction import ToolInteractionSettlement

FINISHED = {"action_end_tool", "action_error_tool"}


class AsyncTool:
    def __init__(
        self,
        outcome: Any,
        *,
        delay: float = 0.0,
        name: str = "work",
        on_run: Callable[[], None] | None = None,
    ) -> None:
        self.metadata = SimpleNamespace(name=name, description="")
        self.outcome = outcome
        self.delay = delay
        self.on_run = on_run

    async def run_json_async(self, args: dict[str, Any]) -> Any:
        if self.on_run is not None:
            self.on_run()
        await asyncio.sleep(self.delay)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class ExecuteTool(AsyncTool):
    """Runs on a worker thread."""

    run_json_async = None  # type: ignore[assignment]

    def execute(self) -> Any:
        if self.on_run is not None:
            self.on_run()
        time.sleep(self.delay)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class AinvokeTool(AsyncTool):
    run_json_async = None  # type: ignore[assignment]

    async def ainvoke(self, args: dict[str, Any]) -> Any:
        return await AsyncTool.run_json_async(self, args)


class CallableTool(ExecuteTool):
    execute = None  # type: ignore[assignment]

    def __call__(self) -> Any:
        return ExecuteTool.execute(self)


class _FakeClock:
    """``time`` for the timer in ``react``: moves only when a test moves it."""

    def __init__(self) -> None:
        self.now = 0.0

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def perf_counter(self) -> float:
        return self.now


def _call(name: str = "work", args: Any = None, call_id: str = "call-1") -> dict:
    return {"id": call_id, "name": name, "args": {} if args is None else args}


def _finished(tracer: TraceEventRecorder) -> list[dict[str, Any]]:
    return [e["data"] for e in tracer.events if e["event_type"] in FINISHED]


async def _run(tools: list[Any], call: dict, **kwargs: Any) -> list[dict[str, Any]]:
    tracer = TraceEventRecorder()
    pattern = kwargs.pop("pattern", None) or ReActPattern()
    await pattern._execute_tool_safely(
        call, tools, PatternRuntime(tracer=tracer), **kwargs
    )
    return _finished(tracer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_type", [AsyncTool, ExecuteTool, AinvokeTool, CallableTool]
)
@pytest.mark.parametrize(
    "outcome",
    [{"success": True}, {"success": False, "error": "no"}, RuntimeError("boom")],
    ids=["succeeded", "reported-failure", "raised"],
)
async def test_a_call_that_ran_reports_how_long_the_tool_ran(
    tool_type: Any, outcome: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The duration does not depend on the diagnostics log being on.
    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "0")
    clock = _FakeClock()
    monkeypatch.setattr(react_module, "time", clock)
    pattern = ReActPattern()
    check_arguments = pattern._tool_args_for_execution

    def slow_argument_check(tool_call: dict, tool: Any) -> dict[str, Any]:
        clock.advance(2.0)
        return check_arguments(tool_call, tool)

    monkeypatch.setattr(pattern, "_tool_args_for_execution", slow_argument_check)

    class SlowStartRuntime(PatternRuntime):
        async def on_tool_start(self, *, tool_call: dict[str, Any]) -> None:
            clock.advance(1.0)
            await super().on_tool_start(tool_call=tool_call)

    tracer = TraceEventRecorder()
    tool = tool_type(outcome, on_run=lambda: clock.advance(5.0))

    await pattern._execute_tool_safely(_call(), [tool], SlowStartRuntime(tracer=tracer))

    [data] = _finished(tracer)
    # Only the 5 seconds inside the tool count: not the second spent writing
    # the start event, nor the 2 seconds finding the tool and checking its
    # arguments.
    assert type(data["duration_ms"]) is int
    assert data["duration_ms"] == 5000


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_type", [ExecuteTool, CallableTool])
async def test_a_synchronous_tool_counts_its_wait_for_a_worker_thread(
    tool_type: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The duration is how long the model waits, so a worker thread that is
    # not free yet counts.
    clock = _FakeClock()
    monkeypatch.setattr(react_module, "time", clock)
    to_thread = asyncio.to_thread

    async def queued(fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        clock.advance(3.0)
        return await to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", queued)
    tool = tool_type({"success": True}, on_run=lambda: clock.advance(5.0))

    [data] = await _run([tool], _call())

    assert data["duration_ms"] == 8000


@pytest.mark.asyncio
async def test_arguments_the_tool_rejects_still_count_as_a_call() -> None:
    class StrictTool:
        name = "work"

        async def execute(self, *, required: str) -> Any:
            return {"success": True}

    [data] = await _run([StrictTool()], _call(args={"other": 1}))

    assert "unexpected keyword argument" in data["error"]
    assert data["duration_ms"] >= 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tools", "call"),
    [
        ([], _call("missing")),
        ([AsyncTool({"success": True})], _call(args=["not", "a", "mapping"])),
        ([SimpleNamespace(name="work")], _call()),
    ],
    ids=["unknown-tool", "invalid-arguments", "no-executor"],
)
async def test_a_call_that_never_reached_the_tool_has_no_duration(
    tools: list[Any], call: dict
) -> None:
    [data] = await _run(tools, call)

    assert data["error"]
    assert "duration_ms" not in data


@pytest.mark.asyncio
async def test_a_deferred_tool_that_is_not_loaded_has_no_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pattern = ReActPattern()
    monkeypatch.setattr(pattern, "_deferred_tool_unloaded", lambda *_: True)
    monkeypatch.setattr(pattern, "_deferred_tool_unloaded_message", lambda *_: "load")

    [data] = await _run([AsyncTool({"success": True})], _call(), pattern=pattern)

    assert "duration_ms" not in data


@pytest.mark.asyncio
async def test_a_suppressed_duplicate_write_has_no_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pattern = ReActPattern()
    monkeypatch.setattr(
        pattern, "_suppressed_duplicate_write_result", lambda *_: {"success": True}
    )

    [data] = await _run([AsyncTool({"success": True})], _call(), pattern=pattern)

    assert "duration_ms" not in data


@pytest.mark.asyncio
async def test_a_recovered_outcome_emits_no_finished_event() -> None:
    class CommittedRuntime(PatternRuntime):
        async def load_committed_tool_outcome(self, tool_call: Any) -> Any:
            return {"result": {"success": True}, "error": None}

    tracer = TraceEventRecorder()
    tool = AsyncTool(RuntimeError("must not run"))

    result = await ReActPattern()._execute_tool_safely(
        _call(), [tool], CommittedRuntime(tracer=tracer)
    )

    assert result == {"success": True}
    assert _finished(tracer) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        {"success": False, "status": "waiting_for_user", "message": "ok?"},
        {
            "success": False,
            "is_error": True,
            "error": "expired",
            "failure_code": "authentication_required",
        },
    ],
    ids=["asks-the-user", "needs-authentication"],
)
async def test_a_call_waiting_for_the_user_has_no_duration(
    result: dict[str, Any],
) -> None:
    [data] = await _run([AsyncTool(result)], _call())

    assert data["status"] == "waiting_for_user"
    assert "duration_ms" not in data


@pytest.mark.asyncio
async def test_an_interrupted_call_has_no_duration() -> None:
    class RunningTool(AsyncTool):
        started = asyncio.Event()

        async def run_json_async(self, args: dict[str, Any]) -> Any:
            self.started.set()
            return await super().run_json_async(args)

    tracer = TraceEventRecorder()
    runtime = PatternRuntime(tracer=tracer)
    tool = RunningTool({"success": True}, delay=60)
    task = asyncio.create_task(
        ReActPattern()._execute_tool_safely(_call(), [tool], runtime)
    )
    await asyncio.wait_for(tool.started.wait(), timeout=10)
    runtime.request_interrupt("stop")

    with pytest.raises(ToolCallInterrupted):
        await task
    [data] = _finished(tracer)
    assert data["interrupted"] is True
    assert "duration_ms" not in data


@pytest.mark.asyncio
async def test_a_tool_that_cancels_itself_emits_no_finished_event() -> None:
    tracer = TraceEventRecorder()

    with pytest.raises(asyncio.CancelledError):
        await ReActPattern()._execute_tool_safely(
            _call(),
            [AsyncTool(asyncio.CancelledError())],
            PatternRuntime(tracer=tracer),
        )

    assert _finished(tracer) == []


@pytest.mark.asyncio
async def test_concurrent_calls_keep_their_own_durations() -> None:
    tracer = TraceEventRecorder()
    pattern, runtime = ReActPattern(), PatternRuntime(tracer=tracer)
    tools = [
        AsyncTool({"success": True}, delay=0.3, name="slow"),
        AsyncTool({"success": True}, name="fast"),
    ]

    await asyncio.gather(
        *(
            pattern._execute_tool_safely(_call(name, call_id=name), tools, runtime)
            for name in ("slow", "fast")
        )
    )

    durations = {d["tool_name"]: d["duration_ms"] for d in _finished(tracer)}
    assert durations["slow"] >= 290
    assert durations["fast"] < durations["slow"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "wrap",
    [
        lambda parent: _AutoChildRuntime(parent, None, None),  # type: ignore[arg-type]
        lambda parent: _DAGStepRuntime(parent, None, ExecutionContext(), "s1"),  # type: ignore[arg-type]
    ],
    ids=["auto", "dag"],
)
@pytest.mark.parametrize("outcome", [{"success": True}, RuntimeError("boom")])
async def test_nested_runtimes_keep_the_duration(wrap: Any, outcome: Any) -> None:
    tracer = TraceEventRecorder()
    runtime = wrap(PatternRuntime(tracer=tracer))

    await ReActPattern()._execute_tool_safely(_call(), [AsyncTool(outcome)], runtime)

    [data] = _finished(tracer)
    assert "duration_ms" in data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settlement",
    [
        ToolInteractionSettlement.succeeded({"success": True}),
        ToolInteractionSettlement.failed(error="no"),
    ],
    ids=["succeeded", "failed"],
)
async def test_settling_a_waiting_call_reports_no_duration(settlement: Any) -> None:
    tracer = TraceEventRecorder()
    pattern = ReActPattern()
    runtime = PatternRuntime(tracer=tracer)
    runtime.active_turn_id = "turn-1"
    context = ExecutionContext(execution_id="settle")
    await pattern._execute_tool_safely(
        _call("approval_gate", {"expression": "1"}), [SettlementApprovalTool()], runtime
    )
    record = pattern._record_for_tool_call_id("call-1")
    context.add_tool_result(
        "approval_gate", record.result, "call-1", invocation_id=record.invocation_id
    )
    pattern.pending_tool_interaction_responses = [
        {
            "tool_name": "approval_gate",
            "tool_call_id": "call-1",
            "invocation_id": record.invocation_id,
            "interaction_id": "publish-interaction-1",
            "response": "Approve",
        }
    ]

    await pattern._deliver_pending_tool_interaction_responses(
        tools=[SettlementApprovalTool(resume_result=settlement)],
        context=context,
        runtime=runtime,
    )

    waiting, settled = _finished(tracer)
    assert settled["settlement_delivery"] is True
    assert "duration_ms" not in waiting
    assert "duration_ms" not in settled
