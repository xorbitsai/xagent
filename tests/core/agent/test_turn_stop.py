"""Stopping a turn: the run is cancelled at once and each cut call is recorded."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import pytest

from tests.core.agent.concurrency_harness import FakeTool, make_react, make_tool_call
from tests.core.agent.turn_stop_harness import (
    CHECKPOINT,
    LLM_START,
    MODES,
    TOOL_END,
    TOOL_START,
    RecordingTracer,
    ToolCallingLLM,
    build_pattern,
    let_run,
    run_pattern,
    start_turn,
    tool_call_response,
    wait_for,
)
from xagent.core.agent import ExecutionContext, PatternRuntime, PlanStep
from xagent.core.agent.budget import (
    ExecutionBudget,
    ExecutionBudgetPolicy,
    active_execution_budget,
)
from xagent.core.agent.checkpoint import ExecutionEventPersistenceError
from xagent.core.agent.pattern.auto.auto import AutoPattern, _AutoChildRuntime
from xagent.core.agent.pattern.dag.dag import _DAGStepRuntime
from xagent.core.agent.turn_stop import (
    STOP_CUT_UNKNOWN_MESSAGE,
    TurnStopSignal,
    active_turn_stop_signal,
)
from xagent.core.guardrails.output import OutputDecision
from xagent.core.model.chat.token_context import reset_token_usage
from xagent.core.model.chat.types import ChunkType, StreamChunk
from xagent.web.services import external_task_cancel
from xagent.web.services.task_execution import BackgroundTaskManager
from xagent.web.services.task_execution_context_service import summarize_tool_event

STEP_START = "step_start_dag"


def stop(signal: TurnStopSignal, task: asyncio.Task[Any]) -> None:
    """What the external cancel does: mark the stop, then cancel the run."""
    signal.request()
    task.cancel()


async def ended(task: asyncio.Task[Any]) -> None:
    await asyncio.wait([task], timeout=10)
    assert task.cancelled()


def assert_cut(end: dict[str, Any]) -> None:
    assert end["success"] is False
    assert end["interrupted"] is True
    assert end["outcome_unknown"] is True
    assert end["error"] == end["interrupt_reason"] == STOP_CUT_UNKNOWN_MESSAGE


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("write_fails", [False, True], ids=["written", "refused"])
async def test_stop_records_the_cut_call(
    mode: str, write_fails: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A refused write is logged; the run still ends by the cancel."""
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
    with caplog.at_level(logging.ERROR):
        stop(signal, task)
        await ended(task)

    assert ("write refused" in caplog.text) is write_fails
    assert (signal.cut_calls_recorded, signal.cut_call_record_failures) == (
        (0, 1) if write_fails else (1, 0)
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


@pytest.mark.parametrize(
    ("model_turn", "stop_at"),
    [
        ("answers", "model_call"),
        ("read", "model_call"),
        ("send_message", "model_call"),
        ("answers", "next_step_scheduled"),
        ("answers", "next_step_checkpoint"),
        ("read", "tool_checkpoint"),
    ],
)
async def test_stop_starts_nothing_in_a_sibling_step(
    model_turn: str, stop_at: str
) -> None:
    """Nothing a sibling step would do after the stop is announced or metered."""
    model_started, model_finish = asyncio.Event(), asyncio.Event()

    class SiblingLLM(ToolCallingLLM):
        async def chat(self, **kwargs: Any) -> Any:
            if "Write A" in str(kwargs["messages"][-3:]):
                return await super().chat(**kwargs)
            model_started.set()
            await model_finish.wait()
            if model_turn == "answers":
                return {"content": "B done", "done": True}
            response = tool_call_response((model_turn, "call-b"))
            response["tool_calls"][0]["function"]["arguments"] = '{"message": "hi"}'
            return response

    write = FakeTool("write", gate=asyncio.Event())
    read = FakeTool("read")

    async def on_event(event_type: str, data: dict[str, Any]) -> None:
        if event_type != CHECKPOINT:
            return
        metadata = data["metadata"]
        if (
            stop_at == "next_step_checkpoint"
            and data["label"] == "dag_before_step"
            and metadata["active_step_id"] == "c"
        ) or (
            stop_at == "tool_checkpoint"
            and data["label"].endswith("before_tool")
            and metadata["tool_call"]["name"] == "read"
        ):
            asyncio.get_running_loop().call_soon(stop, signal, task)
            await asyncio.sleep(0)

    tracer = RecordingTracer(on_event)
    usage = reset_token_usage()
    task, signal, runtime = start_turn(
        build_pattern(
            "dag",
            [],
            steps=[
                PlanStep(id="a", task="Write A", tool_names=["write"]),
                PlanStep(id="b", task="Think B", tool_names=["read"]),
                PlanStep(id="c", task="After B", dependencies=["b"]),
            ],
        ),
        tools=[write, read],
        llm=SiblingLLM(("write", "call-a")),
        tracer=tracer,
    )
    await wait_for(lambda: model_started.is_set() and bool(write.calls))
    if stop_at == "model_call":
        stop(signal, task)
    if stop_at == "next_step_scheduled":
        [step_b] = [t for t in asyncio.all_tasks() if t.get_name() == "dag_step_b"]
        step_b.add_done_callback(
            lambda _: asyncio.get_running_loop().call_soon(stop, signal, task)
        )
    before = {
        kind: len(tracer.of(kind)) for kind in (STEP_START, LLM_START, TOOL_START)
    }
    model_finish.set()
    await ended(task)

    assert {kind: len(tracer.of(kind)) for kind in before} == before
    assert read.calls == []
    assert usage.tool_calls == 1
    assert runtime.outbound_messages == []
    [end] = [e for e in tracer.of(TOOL_END) if e["tool_name"] == "write"]
    assert_cut(end)


@pytest.mark.parametrize("held_at", ["review", "delivery"])
@pytest.mark.parametrize("tool_name", ["ask_user_question", "send_message"])
async def test_stop_sends_nothing_from_a_sibling_step(
    tool_name: str, held_at: str
) -> None:
    """The cut call of the other step is still cleaning up, and is recorded."""
    cleaning, finish_cleanup = asyncio.Event(), asyncio.Event()
    held, go_on = asyncio.Event(), asyncio.Event()
    delivered: list[str] = []

    class SlowCleanupTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            try:
                return await super().execute(**kwargs)
            finally:
                cleaning.set()
                await finish_cleanup.wait()

    class AskingLLM(ToolCallingLLM):
        async def chat(self, **kwargs: Any) -> Any:
            if "Write A" in str(kwargs["messages"][-3:]):
                return await super().chat(**kwargs)
            if not read.calls:
                return tool_call_response(("read", "call-read"))
            response = tool_call_response((tool_name, "call-b"))
            response["tool_calls"][0]["function"]["arguments"] = json.dumps(
                {
                    "message": "Which account?",
                    "interactions": [
                        {"type": "text_input", "field": "account", "label": "Account"}
                    ],
                }
            )
            return response

    async def hold(stage: str) -> None:
        if stage == held_at:
            held.set()
            await go_on.wait()

    class Reviewer:
        async def check(self, content: str, **_kwargs: Any) -> OutputDecision:
            await hold("review")
            return OutputDecision("allow", content)

    async def deliver(payload: dict[str, Any]) -> None:
        await hold("delivery")
        delivered.append(payload["message"])

    write = SlowCleanupTool("write", gate=asyncio.Event())
    read = FakeTool("read")
    tracer = RecordingTracer()
    task, signal, _ = start_turn(
        build_pattern(
            "dag",
            [],
            steps=[
                PlanStep(id="a", task="Write A", tool_names=["write"]),
                PlanStep(id="b", task="Ask B", tool_names=["read"]),
            ],
        ),
        tools=[write, read],
        llm=AskingLLM(("write", "call-a")),
        tracer=tracer,
        output_guardrail=Reviewer(),
        outbound_message_handler=deliver,
    )
    await wait_for(lambda: held.is_set() and bool(write.calls))
    stop(signal, task)
    await asyncio.wait_for(cleaning.wait(), timeout=10)
    go_on.set()
    await let_run()
    assert delivered == []
    finish_cleanup.set()
    await ended(task)

    [end] = [e for e in tracer.of(TOOL_END) if e["tool_name"] == "write"]
    assert_cut(end)
    assert delivered == []


@pytest.mark.parametrize("held_at", ["admission", "review"])
async def test_stop_sends_no_budget_warning_from_a_batch_call(held_at: str) -> None:
    """A parallel ReAct call that reaches the soft limit warns no one."""
    checking, go_on = asyncio.Event(), asyncio.Event()
    delivered: list[dict[str, Any]] = []
    budget = ExecutionBudget(policy=ExecutionBudgetPolicy(max_tokens=100))
    write = FakeTool("write", gate=asyncio.Event(), concurrency_safe=True)

    async def interrupt_checker() -> bool:
        if write.calls and held_at == "admission":
            checking.set()
            await go_on.wait()
        return False

    class Reviewer:
        async def check(self, content: str, **_kwargs: Any) -> OutputDecision:
            if held_at == "review":
                checking.set()
                await go_on.wait()
            return OutputDecision("allow", content)

    async def reach_soft_limit(event_type: str, data: dict[str, Any]) -> None:
        if event_type == TOOL_START and data["tool_name"] == "read":
            await wait_for(lambda: bool(write.calls))
            budget.record_usage(85, 0)

    token = active_execution_budget.set(budget)
    try:
        task, signal, _ = start_turn(
            make_react(parallel=True),
            tools=[write, FakeTool("read", concurrency_safe=True)],
            llm=ToolCallingLLM(("write", "call-a"), ("read", "call-b")),
            tracer=RecordingTracer(reach_soft_limit),
            interrupt_checker=interrupt_checker,
            output_guardrail=Reviewer(),
            outbound_message_handler=delivered.append,
        )
    finally:
        active_execution_budget.reset(token)
    await asyncio.wait_for(checking.wait(), timeout=10)
    stop(signal, task)
    go_on.set()
    await ended(task)

    assert delivered == []


async def test_stop_announces_no_batch_call_that_has_not_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parallel ReAct call still being prepared is neither announced nor metered."""
    preparing, go_on = asyncio.Event(), asyncio.Event()

    async def load(self: PatternRuntime, tool_call: dict[str, Any]) -> None:
        if tool_call["name"] == "read":
            preparing.set()
            await go_on.wait()

    monkeypatch.setattr(PatternRuntime, "load_committed_tool_outcome", load)
    write = FakeTool("write", gate=asyncio.Event(), concurrency_safe=True)
    read = FakeTool("read", concurrency_safe=True)
    tracer = RecordingTracer()
    usage = reset_token_usage()
    task, signal, _ = start_turn(
        make_react(parallel=True),
        tools=[write, read],
        llm=ToolCallingLLM(("write", "call-a"), ("read", "call-b")),
        tracer=tracer,
    )
    await wait_for(lambda: preparing.is_set() and bool(write.calls))
    stop(signal, task)
    go_on.set()
    await ended(task)

    assert [start["tool_name"] for start in tracer.of(TOOL_START)] == ["write"]
    assert [end["tool_name"] for end in tracer.of(TOOL_END)] == ["write"]
    assert usage.tool_calls == 1
    assert read.calls == []


@pytest.mark.parametrize("failure", ["model_error", "storage_fault"])
async def test_sibling_failure_at_the_stop_costs_no_record(failure: str) -> None:
    """A step failing as the stop comes does not cancel the cut call's record.

    A storage fault at that moment then ends with the cancel, not as a failed
    run.
    """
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
    await ended(task)

    [end] = tracer.of(TOOL_END)
    assert_cut(end)


@pytest.mark.parametrize("queued", ["book", "send_message"])
@pytest.mark.parametrize("cleanup", ["raises", "returns"])
async def test_one_cancel_ends_the_run_and_admits_no_more_work(
    cleanup: str, queued: str
) -> None:
    """Also when the cut tool swallows the cancellation and returns.

    Its result is then recorded as it is, and the call queued behind it, a tool
    or a message, is not started.
    """
    cleaning = asyncio.Event()
    delivered: list[dict[str, Any]] = []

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

    class QueuingLLM(ToolCallingLLM):
        async def chat(self, **kwargs: Any) -> Any:
            response = await super().chat(**kwargs)
            for call in response.get("tool_calls") or []:
                if call["function"]["name"] == "send_message":
                    call["function"]["arguments"] = '{"message": "hi"}'
            return response

    llm = QueuingLLM(("book", "call-1"), (queued, "call-2"))
    tracer, tool = RecordingTracer(), SlowCleanupTool("book")
    task, signal, runtime = start_turn(
        build_pattern("react", ["book"]),
        tools=[tool],
        llm=llm,
        tracer=tracer,
        outbound_message_handler=delivered.append,
    )
    await wait_for(lambda: bool(tool.calls))
    stop(signal, task)
    await asyncio.wait_for(cleaning.wait(), timeout=10)
    await ended(task)

    assert llm.requests == 1
    assert len(tracer.of(LLM_START)) == 1
    assert len(tool.calls) == 1
    assert len(tracer.of(TOOL_START)) == 1
    assert delivered == []
    assert runtime.outbound_messages == []
    [end] = tracer.of(TOOL_END)
    if cleanup == "raises":
        assert_cut(end)
    else:
        assert end["success"] is True
        assert "outcome_unknown" not in end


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


@pytest.mark.parametrize("mode", ["react", "dag"])
async def test_a_stop_after_a_pause_cancels_the_run(mode: str) -> None:
    """The pause already cut the call; the stop decides how the run ends."""
    cleaning, finish = asyncio.Event(), asyncio.Event()

    class SlowCleanupTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await finish.wait()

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
    stop(signal, task)
    await let_run()
    finish.set()
    await ended(task)

    [end] = tracer.of(TOOL_END)
    assert_cut(end)


def _registry_with(task: asyncio.Task[Any], signal: TurnStopSignal) -> Any:
    registry = BackgroundTaskManager()
    registry.attach_stop_signal(7, signal)

    async def hard_cancel(_task_id: int, **_kwargs: Any) -> None:
        task.cancel()
        await asyncio.wait([task])

    registry.cancel_task = hard_cancel  # type: ignore[method-assign]
    return registry


@pytest.mark.parametrize("write_turns", [0, 1, 2, 3])
async def test_stop_announces_no_serial_dag_step(write_turns: int) -> None:
    """A step whose checkpoint is still being written when the stop comes never starts."""
    loop = asyncio.get_running_loop()
    at_checkpoint, written = asyncio.Event(), loop.create_future()
    announced: list[str] = []

    async def on_event(event_type: str, data: dict[str, Any]) -> None:
        if event_type == STEP_START:
            announced.append(data["event_step_id"])
        if (
            event_type == CHECKPOINT
            and data["label"] == "dag_before_step"
            and data["metadata"]["active_step_id"] == "s2"
        ):
            at_checkpoint.set()
            await written

    def finish_write(turns: int) -> None:
        if turns:
            loop.call_soon(finish_write, turns - 1)
        else:
            written.set_result(None)

    class AnswerLLM:
        async def chat(self, **_kwargs: Any) -> Any:
            return {"content": "done", "done": True}

    signal = TurnStopSignal()
    steps = [
        PlanStep(id="s1", task="A"),
        PlanStep(id="s2", task="B", dependencies=["s1"]),
    ]

    async def run() -> Any:
        active_turn_stop_signal.set(signal)
        return await run_pattern(
            build_pattern("dag", [], steps=steps),
            tools=[],
            llm=AnswerLLM(),
            runtime=PatternRuntime(execution_id="7", tracer=RecordingTracer(on_event)),
        )

    task = asyncio.create_task(run())
    await asyncio.wait_for(at_checkpoint.wait(), timeout=10)
    # The write finishes this many loop turns after the stop arrives.
    loop.call_soon(finish_write, write_turns)
    await external_task_cancel._stop_and_cancel_running_turn(
        _registry_with(task, signal), 7
    )
    assert task.cancelled()
    assert announced == ["s1"]


@pytest.mark.parametrize("chunk_turns", [0, 1, 2])
async def test_stop_opens_no_answer_stream(chunk_turns: int) -> None:
    """The first chunk of a native answer stream arrives just after the stop."""
    entered, ready = asyncio.Event(), asyncio.Event()
    frames: list[str] = []

    class StreamingLLM:
        async def chat(self, **_kwargs: Any) -> Any:
            return "x"

        async def stream_chat(self, **_kwargs: Any) -> Any:
            entered.set()
            await ready.wait()
            for _ in range(chunk_turns):
                await asyncio.sleep(0)
            yield StreamChunk(type=ChunkType.TOKEN, delta="hello")
            yield StreamChunk(type=ChunkType.END)

    async def outbound(payload: dict[str, Any]) -> None:
        frames.append(payload["type"])

    signal = TurnStopSignal()
    runtime = PatternRuntime(execution_id="7", outbound_message_handler=outbound)

    async def run() -> Any:
        active_turn_stop_signal.set(signal)
        return await runtime.stream_final_answer(
            StreamingLLM(),
            preemptible=True,
            messages=[{"role": "user", "content": "hi"}],
        )

    task = asyncio.create_task(run())
    await asyncio.wait_for(entered.wait(), timeout=10)
    ready.set()
    await external_task_cancel._stop_and_cancel_running_turn(
        _registry_with(task, signal), 7
    )
    assert task.cancelled()
    assert frames == []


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


@pytest.mark.parametrize("adapter", [_DAGStepRuntime, _AutoChildRuntime])
async def test_pattern_runtime_adapters_forward_the_call(adapter: type) -> None:
    """The DAG and Auto adapters pass the call on, with its step for DAG."""
    calls: list[tuple[str, dict[str, Any]]] = []

    class Parent(PatternRuntime):
        async def run_tool_call(self, invoke: Any, **kwargs: Any) -> Any:
            calls.append(("run", kwargs))

        async def on_tool_cancelled(self, **kwargs: Any) -> None:
            calls.append(("cancelled", kwargs))

    root = ExecutionContext(execution_id="root")
    runtime = (
        _DAGStepRuntime(Parent(), build_pattern("dag", []), root, "step-1")
        if adapter is _DAGStepRuntime
        else _AutoChildRuntime(Parent(), AutoPattern(), root)
    )
    tool_call = make_tool_call("book")
    await runtime.run_tool_call(
        lambda: None, tool_call=tool_call, expected_wait_ms=1000
    )
    await runtime.on_tool_cancelled(tool_call=tool_call, outcome_unknown=True)

    (_, run), (_, cancelled) = calls
    assert run["expected_wait_ms"] == 1000
    assert cancelled["outcome_unknown"] is True
    for forwarded in (run["tool_call"], cancelled["tool_call"]):
        assert forwarded["invocation_id"] == tool_call["invocation_id"]
        if adapter is _DAGStepRuntime:
            assert forwarded["step_id"] == "step-1"


ENTRIES = [
    "_before_work_call",
    "on_tool_start",
    "on_llm_start",
    "on_dag_step_start",
    "send_message",
]


@pytest.mark.parametrize("state", ["no_signal", "not_requested", "requested"])
@pytest.mark.parametrize("entry", ENTRIES)
async def test_each_entry_refuses_work_only_once_the_turn_is_stopped(
    entry: str, state: str
) -> None:
    """A stopped turn gets ``CancelledError`` there and nothing is done.

    Without a signal, or before a stop, each entry works as it always has.
    """
    tracer, delivered, ran = RecordingTracer(), [], []
    runtime = PatternRuntime(
        execution_id="entry", tracer=tracer, outbound_message_handler=delivered.append
    )
    usage = reset_token_usage()

    async def enter() -> None:
        if state != "no_signal":
            signal = TurnStopSignal()
            active_turn_stop_signal.set(signal)
            if state == "requested":
                signal.request()
        context = ExecutionContext(execution_id="entry")
        if entry == "_before_work_call":
            await runtime.run_tool_call(
                lambda: ran.append("tool"), tool_call=make_tool_call("book")
            )
        elif entry == "on_tool_start":
            await runtime.on_tool_start(tool_call=make_tool_call("book"))
        elif entry == "on_llm_start":
            await runtime.on_llm_start(
                context=context, messages=[{"role": "user", "content": "hi"}]
            )
        elif entry == "on_dag_step_start":
            await runtime.on_dag_step_start(
                context=context, step_id="s", data={"step_id": "s"}
            )
        else:
            await runtime.send_message(message="hi")

    task = asyncio.create_task(enter())
    await asyncio.wait([task], timeout=10)
    effects = [*ran, *(kind for kind, _ in tracer.events), *delivered]

    if state == "requested":
        assert task.cancelled()
        assert effects == []
        assert usage.tool_calls == 0
    else:
        assert task.exception() is None
        assert effects != []


async def test_a_message_reviewed_while_the_turn_is_stopped_is_not_sent() -> None:
    reviewing, go_on = asyncio.Event(), asyncio.Event()
    delivered: list[dict[str, Any]] = []

    class Reviewer:
        async def check(self, content: str, **_kwargs: Any) -> OutputDecision:
            reviewing.set()
            await go_on.wait()
            return OutputDecision("allow", content)

    signal = TurnStopSignal()
    runtime = PatternRuntime(
        output_guardrail=Reviewer(), outbound_message_handler=delivered.append
    )

    async def send() -> None:
        active_turn_stop_signal.set(signal)
        await runtime.send_message(message="hi")

    task = asyncio.create_task(send())
    await asyncio.wait_for(reviewing.wait(), timeout=10)
    signal.request()
    go_on.set()
    await asyncio.wait([task], timeout=10)

    assert task.cancelled()
    assert delivered == []
    assert runtime.outbound_messages == []
