"""Stopping a turn in place: cut calls are recorded and nothing new starts."""

from __future__ import annotations

import ast
import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import pytest

import xagent.core.agent.turn_stop as turn_stop_module
from tests.core.agent.concurrency_harness import (
    FakeTool,
    RecordingContext,
    make_react,
    make_tool_call,
)
from tests.core.agent.test_live_input import RecordingAdmission, make_rig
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
    start_turn,
    tool_call_response,
    wait_for,
)
from xagent.core.agent import ExecutionContext, PatternRuntime, PlanStep
from xagent.core.agent.budget import (
    ExecutionBudget,
    ExecutionBudgetPolicy,
    active_execution_budget,
    budget_warning_handler,
)
from xagent.core.agent.checkpoint import ExecutionEventPersistenceError
from xagent.core.agent.live_input import LiveInputOffer, LiveInputResult
from xagent.core.agent.pattern.auto.auto import AutoPattern, _AutoChildRuntime
from xagent.core.agent.pattern.dag.dag import _DAGStepRuntime
from xagent.core.agent.turn_stop import (
    STOP_CUT_UNKNOWN_MESSAGE,
    TurnStopSignal,
    active_turn_stop_signal,
    register_parallel_step,
)
from xagent.core.guardrails.output import OutputDecision
from xagent.core.model.chat.token_context import reset_token_usage
from xagent.web.services.task_execution_context_service import summarize_tool_event

STEP_START = "step_start_dag"


async def cancel(task: asyncio.Task[Any]) -> None:
    task.cancel()
    await asyncio.wait([task], timeout=10)
    assert task.cancelled()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "tool_exit",
    [
        "success",
        "business_failure",
        "needs_user",
        "persistence",
        "error",
        "stop_after_exit",
    ],
)
async def test_stop_drain_every_tool_exit_releases_and_parks(
    mode: str, tool_exit: str
) -> None:
    """Whatever way a running call ends, the stop stops waiting for it.

    The stop is requested without cutting the call, so the call leaves through
    its own exit. In ``stop_after_exit`` it arrives later, while the next model
    call is being prepared.
    """
    gate = asyncio.Event()
    results: dict[str, Any] = {
        "business_failure": {"success": False, "error": "refused"},
        "needs_user": {"status": "waiting_for_user", "message": "Sign in"},
    }
    tool = FakeTool(
        "book",
        gate=gate,
        result=results.get(tool_exit),
        raises=RuntimeError("boom") if tool_exit == "error" else None,
    )

    def on_event(event_type: str, data: dict[str, Any]) -> None:
        if tool_exit == "persistence" and event_type == TOOL_END:
            raise ExecutionEventPersistenceError("write refused")
        if (
            event_type == CHECKPOINT
            and data["label"].endswith("before_llm")
            and gate.is_set()
        ):
            signal.request()

    tracer = RecordingTracer(on_event)
    task, signal, runtime = start_turn(
        build_pattern(mode, ["book"]),
        tools=[tool],
        llm=ToolCallingLLM(("book", "call-1")),
        tracer=tracer,
    )
    await wait_for(lambda: signal.running_count == 1 and bool(tool.calls))
    llm_starts = len(tracer.of(LLM_START))
    if tool_exit != "stop_after_exit":
        signal.request()
        assert not signal.parked.is_set()
    gate.set()
    await asyncio.wait_for(signal.parked.wait(), timeout=10)
    await let_run()

    assert signal.running_count == 0
    assert len(tracer.of(LLM_START)) == llm_starts
    if tool_exit == "persistence":
        assert task.done()
        with pytest.raises(ExecutionEventPersistenceError):
            await task
        return
    assert not task.done()
    assert runtime.outbound_messages == []
    await cancel(task)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("write_fails", [False, True], ids=["written", "refused"])
async def test_cut_call_is_recorded_before_it_is_released(
    mode: str, write_fails: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """The stop waits for the write, and a refused write does not fail the run."""
    tool = FakeTool("book", gate=asyncio.Event())
    write_started, finish_write = asyncio.Event(), asyncio.Event()

    async def hold_end(event_type: str, _data: dict[str, Any]) -> None:
        if event_type == TOOL_END:
            write_started.set()
            await finish_write.wait()
            if write_fails:
                raise ExecutionEventPersistenceError("write refused")

    tracer = RecordingTracer(hold_end)
    task, signal, _ = start_turn(
        build_pattern(mode, ["book"]),
        tools=[tool],
        llm=ToolCallingLLM(("book", "call-1")),
        tracer=tracer,
    )
    await wait_for(lambda: signal.running_count == 1 and bool(tool.calls))
    signal.request()
    signal.expire()
    await asyncio.wait_for(write_started.wait(), timeout=10)
    await let_run()
    assert signal.running_count == 1
    assert not signal.parked.is_set()

    finish_write.set()
    await asyncio.wait_for(signal.parked.wait(), timeout=10)
    await let_run()
    assert signal.running_count == 0
    assert not task.done()
    assert ("write refused" in caplog.text) is write_fails
    if not write_fails:
        [start], [end] = tracer.of(TOOL_START), tracer.of(TOOL_END)
        assert end["event_step_id"] == start["event_step_id"]
        assert mode != "dag" or end["event_step_id"] == "step"
    await cancel(task)


async def test_batch_parks_one_call_while_another_fails_to_persist(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The batch is cancelled, and the sibling's storage fault is in the log."""
    write_started, fail_write = asyncio.Event(), asyncio.Event()
    cut = FakeTool("cut", concurrency_safe=True, gate=asyncio.Event())
    done = FakeTool("done", concurrency_safe=True)

    async def fail_done(event_type: str, data: dict[str, Any]) -> None:
        if event_type == TOOL_END and data["tool_name"] == "done":
            write_started.set()
            await fail_write.wait()
            raise ExecutionEventPersistenceError("write refused")

    tracer = RecordingTracer(fail_done)
    signal = TurnStopSignal()
    pattern = make_react(parallel=True)

    async def run() -> Any:
        active_turn_stop_signal.set(signal)
        return await pattern._run_concurrent_batch(
            [make_tool_call("cut"), make_tool_call("done")],
            [cut, done],
            PatternRuntime(execution_id="batch", tracer=tracer),
            RecordingContext(),
        )

    task = asyncio.create_task(run())
    await asyncio.wait_for(write_started.wait(), timeout=10)
    await wait_for(lambda: signal.running_count == 2)
    with caplog.at_level(logging.ERROR):
        signal.request()
        signal.expire()
        await wait_for(lambda: bool(tracer.of(TOOL_END)))
        assert not signal.parked.is_set()
        fail_write.set()
        await asyncio.wait_for(signal.parked.wait(), timeout=10)
    await let_run()
    assert not task.done()
    assert "write refused" in caplog.text
    await cancel(task)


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
async def test_stop_starts_no_dag_step_after_a_sibling_model_call_ends(
    model_turn: str, stop_at: str
) -> None:
    """A parallel step with no running tool call ends with the stop.

    The stop arrives while its model call runs, before the step that call made
    ready begins, or while that step or the tool call it asked for is writing
    its checkpoint.
    """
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
        # Keeps the turn between the stop and the cancel, as a slow write does.
        if event_type == TOOL_END:
            await asyncio.Event().wait()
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
            # A stop comes from outside the step, while the write is awaited.
            asyncio.get_running_loop().call_soon(stop)
            await asyncio.sleep(0)

    def stop() -> None:
        signal.request()
        signal.expire()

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
        stop()
    if stop_at == "next_step_scheduled":
        [step_b] = [t for t in asyncio.all_tasks() if t.get_name() == "dag_step_b"]
        # One turn of the loop later the coordinator has created the next task.
        step_b.add_done_callback(lambda _: asyncio.get_running_loop().call_soon(stop))
    before = {
        kind: len(tracer.of(kind)) for kind in (STEP_START, LLM_START, TOOL_START)
    }
    assert before[STEP_START] == 2
    assert usage.tool_calls == 1
    model_finish.set()
    await wait_for(lambda: signal.requested)
    await let_run()

    assert {kind: len(tracer.of(kind)) for kind in before} == before
    assert read.calls == []
    assert usage.tool_calls == 1
    assert runtime.outbound_messages == []
    assert not task.done()
    await cancel(task)


@pytest.mark.parametrize("held_at", ["review", "delivery"])
@pytest.mark.parametrize("tool_name", ["ask_user_question", "send_message"])
async def test_stop_ends_a_parallel_step_that_is_sending(
    tool_name: str, held_at: str
) -> None:
    """The review or the delivery that a stop finds under way sends nothing.

    The sending step had a tool call before, which no longer counts. The cut
    call of the other step is still cleaning up meanwhile, and is recorded
    afterwards.
    """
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
    signal.request()
    signal.expire()
    await asyncio.wait_for(cleaning.wait(), timeout=10)
    go_on.set()
    await let_run()
    assert delivered == []
    assert not signal.parked.is_set()

    finish_cleanup.set()
    await asyncio.wait_for(signal.parked.wait(), timeout=10)
    await let_run()
    [end] = [e for e in tracer.of(TOOL_END) if e["tool_name"] == "write"]
    assert end["outcome_unknown"] is True
    assert delivered == []
    assert not task.done()
    await cancel(task)


@pytest.mark.parametrize("held_at", ["admission", "review"])
async def test_stop_sends_no_budget_warning_from_a_batch_call(held_at: str) -> None:
    """A parallel ReAct call is held before it warns about the token budget."""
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
    signal.request()
    signal.expire()
    go_on.set()
    await let_run()

    assert budget.soft_reached
    assert delivered == []
    await cancel(task)


@pytest.mark.parametrize("tool_running", [False, True])
async def test_stop_cancels_an_idle_step_only_once(tool_running: bool) -> None:
    """A second cancel would cut short what the step does to clean up."""
    model_started = asyncio.Event()
    cleaned: list[bool] = []

    class SlowToCloseLLM(ToolCallingLLM):
        async def chat(self, **kwargs: Any) -> Any:
            if "Write A" in str(kwargs["messages"][-3:]):
                if tool_running:
                    return await super().chat(**kwargs)
            else:
                model_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.05)
                cleaned.append(True)

    write = FakeTool("write", gate=asyncio.Event())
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
        llm=SlowToCloseLLM(("write", "call-a")),
        tracer=RecordingTracer(),
    )
    await wait_for(
        lambda: model_started.is_set() and bool(write.calls or not tool_running)
    )
    await let_run()
    signal.request()
    signal.expire()
    await asyncio.wait_for(signal.parked.wait(), timeout=10)
    await cancel(task)
    assert len(cleaned) == (1 if tool_running else 2)


async def test_a_step_is_idle_only_after_its_last_call_is_released() -> None:
    """Calls of one parallel batch share a step."""
    signal, registered = TurnStopSignal(), asyncio.Event()
    cut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

    async def step() -> None:
        active_turn_stop_signal.set(signal)
        register_parallel_step()
        signal.register_call("done", asyncio.get_running_loop().create_future())
        signal.register_call("cut", cut)
        signal.release_call("done")
        registered.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(step())
    await registered.wait()
    signal.request()
    signal.expire()
    await let_run()

    assert cut.cancelled()
    assert not task.done()
    await cancel(task)


async def test_a_step_cancelled_without_a_stop_cancels_the_run() -> None:
    """Only a stop may end one step and leave the turn waiting."""

    class WaitingLLM(ToolCallingLLM):
        async def chat(self, **kwargs: Any) -> Any:
            await asyncio.Event().wait()

    task, _, _ = start_turn(
        build_pattern(
            "dag",
            [],
            steps=[PlanStep(id="a", task="A"), PlanStep(id="b", task="B")],
        ),
        tools=[],
        llm=WaitingLLM(),
        tracer=RecordingTracer(),
    )
    await let_run()
    [step_a] = [t for t in asyncio.all_tasks() if t.get_name() == "dag_step_a"]
    step_a.cancel()
    await asyncio.wait([task], timeout=10)
    assert task.cancelled()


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
    signal.request()
    signal.expire()
    go_on.set()
    await let_run()

    assert [start["tool_name"] for start in tracer.of(TOOL_START)] == ["write"]
    assert [end["tool_name"] for end in tracer.of(TOOL_END)] == ["write"]
    assert usage.tool_calls == 1
    assert read.calls == []
    await cancel(task)


@pytest.mark.parametrize("failure", ["model_error", "storage_fault"])
async def test_sibling_failure_during_a_stop(failure: str) -> None:
    """A step that failed just before the stop costs a cut call no record.

    A storage fault is the exception: it fails the run at once, as without a
    stop.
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

    def stop(_done: asyncio.Task[Any]) -> None:
        signal.request()
        signal.expire()

    # Runs before the coordinator sees that the sibling is done.
    sibling.add_done_callback(stop)
    model_fails.set()
    await asyncio.wait_for(cleaning.wait(), timeout=10)
    await let_run()
    finish_cleanup.set()
    await asyncio.wait_for(signal.parked.wait(), timeout=10)
    await let_run()

    if failure == "storage_fault":
        assert task.done()
        with pytest.raises(ExecutionEventPersistenceError):
            await task
        return
    [end] = tracer.of(TOOL_END)
    assert end["outcome_unknown"] is True
    assert not task.done()
    await cancel(task)


@pytest.mark.parametrize("running", [0, 1, 2], ids=["none", "one", "two_parallel"])
async def test_immediate_stop_records_every_cut_call(running: int) -> None:
    """Every started call gets an end; two calls may share a provider id."""
    tools = [
        FakeTool(f"tool_{index}", concurrency_safe=True, gate=asyncio.Event())
        for index in range(running)
    ]
    model_started = asyncio.Event()

    class BlockingLLM:
        async def chat(self, **_kwargs: Any) -> Any:
            model_started.set()
            await asyncio.Event().wait()

    tracer = RecordingTracer()
    task, signal, _ = start_turn(
        make_react(parallel=True),
        tools=tools,
        llm=ToolCallingLLM(*((tool.name, "same-id") for tool in tools))
        if running
        else BlockingLLM(),
        tracer=tracer,
    )
    await wait_for(
        lambda: model_started.is_set() if not running else all(t.calls for t in tools)
    )
    assert signal.running_count == running
    signal.request()
    signal.expire()
    await asyncio.wait_for(signal.parked.wait(), timeout=10)
    await cancel(task)

    starts, ends = tracer.of(TOOL_START), tracer.of(TOOL_END)
    assert len(starts) == running
    assert sorted(e["invocation_id"] for e in ends) == sorted(
        s["invocation_id"] for s in starts
    )
    for end in ends:
        assert end["success"] is False
        assert end["interrupted"] is True
        assert end["outcome_unknown"] is True
        assert end["error"] == end["interrupt_reason"] == STOP_CUT_UNKNOWN_MESSAGE


@pytest.mark.parametrize("cleanup", ["raises", "returns"])
async def test_one_cancel_ends_a_run_whose_cut_tool_is_still_cleaning_up(
    cleanup: str,
) -> None:
    """A run that is already being cancelled must not park: no second cancel comes."""
    cleaning = asyncio.Event()

    class SlowCleanupTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cleaning.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if cleanup == "raises":
                    raise
            return {"success": True}

    tracer, tool = RecordingTracer(), SlowCleanupTool("book")
    task, signal, _ = start_turn(
        build_pattern("react", ["book"]),
        tools=[tool],
        llm=ToolCallingLLM(("book", "call-1")),
        tracer=tracer,
    )
    # A call is registered before its tool begins, and one cut that early never
    # reaches the cleanup this test is about.
    await wait_for(lambda: signal.running_count == 1 and bool(tool.calls))
    signal.request()
    signal.expire()
    await asyncio.wait_for(cleaning.wait(), timeout=10)
    task.cancel()
    done, _ = await asyncio.wait([task], timeout=2)

    assert done == {task}
    # A tool that swallows the cancellation hides it from the run as well, which
    # then ends by itself.
    assert task.cancelled() is (cleanup == "raises")
    assert all("outcome_unknown" not in end for end in tracer.of(TOOL_END))


@pytest.mark.parametrize("stop_arrives", ["during_the_check", "before_the_check"])
async def test_stop_holds_work_at_admission(stop_arrives: str) -> None:
    """Admission can yield, so it looks for a stop before and after its checks."""
    signal = TurnStopSignal()
    checks: list[str] = []
    warnings: list[ExecutionBudget] = []
    ran: list[str] = []

    async def interrupt_checker() -> bool:
        checks.append("interrupt")
        signal.request()
        await asyncio.sleep(0)
        return False

    async def warn(budget: ExecutionBudget) -> bool:
        warnings.append(budget)
        return True

    async def run() -> None:
        active_turn_stop_signal.set(signal)
        if stop_arrives == "before_the_check":
            signal.request()
            budget_warning_handler.set(warn)
            active_execution_budget.set(
                ExecutionBudget(
                    policy=ExecutionBudgetPolicy(max_tokens=100), used_tokens=90
                )
            )
        await PatternRuntime(interrupt_checker=interrupt_checker).run_tool_call(
            lambda: ran.append("tool"), tool_call=make_tool_call("book")
        )

    task = asyncio.create_task(run())
    await let_run()
    assert ran == []
    assert warnings == []
    assert len(checks) == (1 if stop_arrives == "during_the_check" else 0)
    assert not task.done()
    await cancel(task)


async def test_stopped_turn_hands_a_waiting_live_message_back() -> None:
    """The message dropped the model call; the stop came before it was taken in."""
    model_started = asyncio.Event()

    async def hold() -> None:
        model_started.set()
        await asyncio.Event().wait()

    signal, admission = TurnStopSignal(), RecordingAdmission()
    token = active_turn_stop_signal.set(signal)
    try:
        rig = make_rig([hold])
        task = rig.start()
    finally:
        active_turn_stop_signal.reset(token)
    await asyncio.wait_for(model_started.wait(), timeout=10)
    assert rig.offer(admission) is LiveInputOffer.QUEUED
    signal.request()
    [runtime] = rig.runtimes
    checkpoints = len(runtime.checkpoints)
    await let_run()

    assert rig.llm.cancelled == 1
    assert admission.events == []
    assert len(runtime.checkpoints) == checkpoints
    assert not task.done()
    await cancel(task)
    await wait_for(lambda: bool(admission.events))
    assert admission.events == [LiveInputResult.RETURNED]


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
    await wait_for(lambda: signal.running_count == 1 and bool(tool.calls))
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
async def test_pattern_runtime_adapters_expose_runtime_surface(adapter: type) -> None:
    """The adapters forward by hand, so each new method needs its own line."""
    assert {"release_tool_call", "park_if_stopping"} <= set(dir(adapter))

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


def test_run_tool_call_sites_pass_tool_call() -> None:
    """A call site without ``tool_call`` is one a stop cannot record."""
    source_root = Path(turn_stop_module.__file__).parents[2]
    sites: dict[str, bool] = {}
    for path in source_root.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if "run_tool_call(" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "run_tool_call"
            ):
                forwards = ast.unparse(node.func.value) == "self.parent"
                sites[f"{path.name}:{node.lineno}"] = forwards or any(
                    keyword.arg == "tool_call" for keyword in node.keywords
                )
    assert len(sites) >= 3
    assert [site for site, passes in sites.items() if not passes] == []
