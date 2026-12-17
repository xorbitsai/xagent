"""Stop one running turn in place, so what it cuts is recorded.

Cancelling a run's coroutine ends it at once, and the tool call it was waiting
for then keeps a start event with no end. An external-scope cancel therefore
asks the turn to stop first: every tool call still running is cut on its own
and recorded with an unknown outcome, a parallel step with no such call is
cancelled at once, and nothing new is started. The run does
not finish itself. It parks where it is, and the cancel that follows ends it
and settles the turn as it always has.

A stop is not a pause: ``PatternRuntime.request_interrupt`` unwinds the run to
a resumable result, a stop never does.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

# Stored with the cut call and shown as its step's error.
STOP_CUT_UNKNOWN_MESSAGE = (
    "Stopped by the user while this call was still running; "
    "whether it took effect is unknown."
)


@dataclass(eq=False)
class _ParallelStep:
    """One of several steps that run side by side, each as its own task."""

    task: asyncio.Task[Any]
    running_calls: set[str] = field(default_factory=set)


_current_step: ContextVar[_ParallelStep | None] = ContextVar(
    "turn_stop_current_step", default=None
)


@dataclass
class TurnStopSignal:
    """The stop request of one turn, shared by every runtime that works on it.

    A tool call stays registered until its end event is written, not merely
    until the tool returns, so ``parked`` means: a stop was requested and no
    tool call still has something to record. Event-loop thread only.
    """

    requested: bool = False
    parked: asyncio.Event = field(default_factory=asyncio.Event)
    max_attached_runtimes: int = 0
    # Steps that the stop itself cancelled. They are cleaning up, and a second
    # cancel would cut that short.
    cancelled_steps: set[asyncio.Task[Any]] = field(default_factory=set)
    # Never set: a parked coroutine leaves only by being cancelled.
    _never: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    _calls: dict[str, asyncio.Future[Any]] = field(default_factory=dict, repr=False)
    _steps: list[_ParallelStep] = field(default_factory=list, repr=False)
    # Patterns running per runtime; one runtime can run nested patterns.
    _runtimes: Counter[int] = field(default_factory=Counter, repr=False)

    def attach(self, runtime: object) -> None:
        self._runtimes[id(runtime)] += 1
        self.max_attached_runtimes = max(
            self.max_attached_runtimes, self.attached_runtimes
        )

    def detach(self, runtime: object) -> None:
        self._runtimes[id(runtime)] -= 1
        if self._runtimes[id(runtime)] <= 0:
            del self._runtimes[id(runtime)]

    @property
    def attached_runtimes(self) -> int:
        return len(self._runtimes)

    @property
    def running_count(self) -> int:
        return len(self._calls)

    def register_call(self, key: str, future: asyncio.Future[Any]) -> None:
        self._calls[key] = future
        step = _current_step.get()
        if step is not None:
            step.running_calls.add(key)

    def release_call(self, key: str) -> None:
        self._calls.pop(key, None)
        step = _current_step.get()
        if step is not None:
            step.running_calls.discard(key)
        self._settle()

    def request(self) -> None:
        """Let nothing new start. Running calls go on until :meth:`expire`.

        Only a step with a running tool call has something to record. Any other
        parallel step is cancelled here, as the cancel that follows would do,
        so it does not go on while the stop waits for the records.
        """
        self.requested = True
        for step in self._steps:
            if not step.running_calls and step.task.cancel():
                self.cancelled_steps.add(step.task)
        self._settle()

    def expire(self) -> None:
        """Cut every call still running.

        A call whose tool already returned is only writing its result, and is
        left to finish that.
        """
        for future in self._calls.values():
            if not future.done():
                future.cancel()

    def _settle(self) -> None:
        if self.requested and not self._calls:
            self.parked.set()

    async def park(self) -> None:
        """Wait to be cancelled."""
        await self._never.wait()


# Set inside the run's own coroutine, so everything the run starts inherits it.
active_turn_stop_signal: ContextVar[TurnStopSignal | None] = ContextVar(
    "active_turn_stop_signal", default=None
)


def register_parallel_step() -> None:
    """Let a stop cancel the current task unless a tool call is running in it.

    For a task that does nothing but run one of several parallel steps. Whoever
    awaits it sees it cancelled while the turn itself is not.
    """
    signal, task = active_turn_stop_signal.get(), asyncio.current_task()
    if signal is not None and task is not None:
        step = _ParallelStep(task)
        _current_step.set(step)
        signal._steps.append(step)


def tool_call_stop_key(tool_call: dict[str, Any] | None) -> str | None:
    """The key a call registers under; ``None`` leaves it to the cancel.

    ``invocation_id`` comes first because a provider can repeat its own ``id``.
    """
    if tool_call is None:
        return None
    key = tool_call.get("invocation_id") or tool_call.get("id")
    return str(key) if key else None
