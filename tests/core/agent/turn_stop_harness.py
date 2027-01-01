"""Drive a real pattern under a turn stop signal, for the stop tests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from tests.core.agent.concurrency_harness import FakeTool
from xagent.core.agent import (
    AutoPattern,
    DAGPattern,
    ExecutionContext,
    ExecutionPlan,
    PatternRuntime,
    PlanStep,
)
from xagent.core.agent.pattern.auto.auto import DECISION_TOOL_NAME
from xagent.core.agent.pattern.react import ReActPattern
from xagent.core.agent.turn_stop import TurnStopSignal, active_turn_stop_signal

MODES = ["react", "dag", "auto"]

TOOL_START = "action_start_tool"
TOOL_END = "action_end_tool"
TOOL_ERROR = "action_error_tool"


class RecordingTracer:
    """Keeps every trace event; ``on_event`` can delay or fail one."""

    def __init__(self, on_event: Callable[[str, dict[str, Any]], Any] | None = None):
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.on_event = on_event

    async def trace_event(
        self,
        event_type: Any,
        task_id: str | None = None,
        step_id: str | None = None,
        data: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> None:
        event = {**(data or {}), "event_step_id": step_id}
        if self.on_event is not None:
            result = self.on_event(event_type.value, event)
            if asyncio.iscoroutine(result):
                await result
        self.events.append((event_type.value, event))

    async def checkpoint(self, **_payload: Any) -> None:
        return None

    def of(self, event_type: str) -> list[dict[str, Any]]:
        return [data for value, data in self.events if value == event_type]


def tool_call_response(*calls: tuple[str, str]) -> dict[str, Any]:
    """A model response calling each ``(tool name, provider call id)``."""
    return {
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }
            for name, call_id in calls
        ]
    }


class ToolCallingLLM:
    """Calls ``calls`` on its first turn, then answers in plain text."""

    def __init__(self, *calls: tuple[str, str]) -> None:
        self.tool_calls = calls
        self.requests = 0

    async def chat(self, **kwargs: Any) -> Any:
        names = {
            schema.get("function", {}).get("name")
            for schema in kwargs.get("tools") or []
        }
        if DECISION_TOOL_NAME in names:
            arguments = {
                "action": "react",
                "reason": "a tool is needed",
                "requires_current_or_external_facts": True,
                "existing_context_sufficient": False,
                "evidence_basis": "tools",
                "missing_verification": "",
            }
            response = tool_call_response((DECISION_TOOL_NAME, "decision"))
            response["tool_calls"][0]["function"]["arguments"] = json.dumps(arguments)
            return response
        self.requests += 1
        if self.requests == 1:
            return tool_call_response(*self.tool_calls)
        return {"content": "done", "done": True}


def build_pattern(
    mode: str, tool_names: list[str], *, steps: list[PlanStep] | None = None
) -> Any:
    if mode == "react":
        return ReActPattern()
    if mode == "auto":
        return AutoPattern()
    plan_steps = steps or [PlanStep(id="step", task="Do it", tool_names=tool_names)]
    return DAGPattern(lambda **_kwargs: ExecutionPlan(steps=list(plan_steps)))


async def run_pattern(
    pattern: Any, *, tools: list[FakeTool], llm: Any, runtime: PatternRuntime
) -> dict[str, Any]:
    context = ExecutionContext(execution_id=runtime.execution_id or "turn-stop")
    context.add_user_message("Do it")
    result: dict[str, Any] = await pattern.run(
        context=context, tools=tools, llm=llm, runtime=runtime
    )
    return result


def start_turn(
    pattern: Any,
    *,
    tools: list[FakeTool],
    llm: Any,
    tracer: RecordingTracer,
    bind_signal: bool = True,
    **runtime_options: Any,
) -> tuple[asyncio.Task[dict[str, Any]], TurnStopSignal, PatternRuntime]:
    """Run ``pattern`` as its own task with a fresh signal bound inside it.

    With ``bind_signal=False`` the signal is returned but the run never sees
    it, like a run started without one.
    """
    signal = TurnStopSignal()
    runtime = PatternRuntime(execution_id="turn-stop", tracer=tracer, **runtime_options)

    async def run() -> dict[str, Any]:
        if bind_signal:
            active_turn_stop_signal.set(signal)
        return await run_pattern(pattern, tools=tools, llm=llm, runtime=runtime)

    return asyncio.create_task(run()), signal, runtime


def stop(
    signal: TurnStopSignal,
    task: asyncio.Task[Any],
    tool_wait_seconds: float | None = None,
) -> None:
    """What the external cancel does: mark the stop, then cancel the run."""
    signal.request(tool_wait_seconds=tool_wait_seconds)
    task.cancel()


def stop_when_the_tool_settles(
    runtime: PatternRuntime, signal: TurnStopSignal, task: asyncio.Task[Any]
) -> None:
    """Stop ``task`` right after its tool returns or raises.

    The stop is scheduled before the tool task wakes its waiter, so the
    cancellation reaches a waiter whose tool has already settled.
    """
    run_tool_call = runtime.run_tool_call
    loop = asyncio.get_running_loop()

    async def stopping_run_tool_call(invoke: Any, **kwargs: Any) -> Any:
        async def settle_then_stop() -> Any:
            try:
                return await invoke()
            finally:
                loop.call_soon(stop, signal, task)

        return await run_tool_call(settle_then_stop, **kwargs)

    runtime.run_tool_call = stopping_run_tool_call  # type: ignore[method-assign]


async def wait_for(predicate: Callable[[], bool]) -> None:
    async def poll() -> None:
        while not predicate():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(poll(), timeout=10)


async def let_run(turns: int = 50) -> None:
    """Give every runnable coroutine the chance to do something it must not."""
    for _ in range(turns):
        await asyncio.sleep(0)
    await asyncio.sleep(0.02)
