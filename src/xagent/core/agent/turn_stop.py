"""Record the tool calls that a stop of one turn cuts.

An external-scope cancel ends the run the way every cancel does: the run's
coroutine is cancelled at once. Without more, a tool call it was waiting for
keeps a start event with no end. A stop marks the turn first. Each call whose
wait the cancel then ends writes its own end event on its way out, before the
cancellation goes on: a call cut while it ran says that its outcome is
unknown, and a call that had already finished keeps its real outcome.

A stop can also let running tools finish. It then sets one point in time for
the whole turn, and ``PatternRuntime.run_tool_call`` keeps the cancellation
from a running tool until the tool settles or that point is reached. The rest
of the run is cancelled at once as usual, and once the tool's end is recorded
the cancellation goes on, so nothing follows the tool's result. Two kinds of
call are cut at once all the same: one whose tool declares that it only reads,
and one that delegates to an agent, whose own running calls are treated one by
one in its own run. The first is recorded as having produced nothing if the
claim is the tool's own; a remote server's claim does not make the outcome
known.

Until the cancel reaches a part of the run, that part goes on exactly as it
does when it is cancelled without a stop. Besides the records and that wait,
the mark itself changes two things:

- A call that a pause had already cut ends with the stop's cancellation
  instead of being handed back as a pause. The run is cancelled rather than
  left to resume, and the call gets one end event, not a pause's and a
  stop's.
- The mark is never cleared. If a tool swallows the stop's cancellation and
  the run goes on, the turn still counts as stopped: a later pause that cuts
  a tool wait ends as a cancellation, and a call cut later by any cancel is
  recorded as cut by the stop. A later pause anywhere else, such as
  during a model call, is still a pause the run can resume from. The cancel
  waits for the continued run to end, and cancels it again if it outlasts
  the cancel's wait. If that run completes, fails or pauses first, the
  cancel finds the task changed and is rejected as stale, as it is without
  a stop; if it ends cancelled, the cancel takes that settlement as its own.

Each trace handler that delivers the end event a stop writes gets at most
``STOP_RECORD_HANDLER_TIMEOUT_SECONDS`` with it, so a client that stops
reading cannot hold the stop. Storing the event has no time limit: an event
writer stores it before any handler runs, and without one the default trace
store, itself a handler, is marked as the store and is not limited, so it
counts and logs the outcome of its own insert.

A stop is not a pause: ``PatternRuntime.request_interrupt`` unwinds the run to
a resumable result, a stop never does.
"""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal

from ..tools.adapters.vibe.agent_tool_names import is_agent_tool_name

logger = logging.getLogger(__name__)

# Stored with the cut call and shown as its step's error.
STOP_CUT_UNKNOWN_MESSAGE = (
    "Stopped by the user while this call was still running; "
    "whether it took effect is unknown."
)

# The same for a call of a tool that is known to only read, when the stop lets
# tools finish: such a call is cut because nothing is lost with it.
STOP_CUT_READ_ONLY_MESSAGE = (
    "Stopped by the user before this read-only call returned; it produced no result."
)

# How long each trace handler may take with the end event a stop writes.
# Storing the event is not limited (see the module docstring); a handler
# past the limit is cancelled, and whatever it has not yet delivered of that
# event is not delivered. The web task service bounds the notice of a
# deferred delivery by its own constant, also five seconds.
STOP_RECORD_HANDLER_TIMEOUT_SECONDS = 5.0


@dataclass
class TurnStopSignal:
    """The stop request of one turn, shared by every runtime that works on it.

    ``requested`` is set just before the run is cancelled and never cleared.
    A cancellation seen while it is set is treated as the stop's, so the call
    it reaches records its end; this holds for the rest of the run, also
    after a tool swallowed the stop's cancellation. The counts are for the
    stop's log line: ``end_event_attempts`` counts the end events written
    for the stop, and ``end_event_failures`` those
    whose write raised. The default trace store logs a failed write and does
    not raise, so an attempt is not proof that the event was stored. A trace
    handler cancelled at ``STOP_RECORD_HANDLER_TIMEOUT_SECONDS`` is not a
    failed write either.

    ``tool_wait_over`` is set only by a stop that lets running tools finish. It
    is done once they have had their time, for every call of the turn at the
    same moment. Event-loop thread only.
    """

    requested: bool = False
    tool_wait_over: asyncio.Future[None] | None = None
    end_event_attempts: int = 0
    end_event_failures: int = 0
    _tool_wait_timer: asyncio.TimerHandle | None = None

    def request(self, *, tool_wait_seconds: float | None = None) -> None:
        self.requested = True
        # A wait that has begun keeps its end: running calls hold on to it.
        if tool_wait_seconds is not None and self.tool_wait_over is None:
            loop = asyncio.get_running_loop()
            self.tool_wait_over = loop.create_future()
            self._tool_wait_timer = loop.call_later(
                tool_wait_seconds, self.end_tool_wait
            )

    def end_tool_wait(self) -> None:
        """Cut the calls the stop still waits for. No effect without a wait."""
        if self._tool_wait_timer is not None:
            self._tool_wait_timer.cancel()
        if self.tool_wait_over is not None and not self.tool_wait_over.done():
            self.tool_wait_over.set_result(None)


# Set inside the run's own coroutine, so everything the run starts inherits it.
active_turn_stop_signal: ContextVar[TurnStopSignal | None] = ContextVar(
    "active_turn_stop_signal", default=None
)


def stop_requested() -> bool:
    """Whether the turn this coroutine works for has been stopped."""
    signal = active_turn_stop_signal.get()
    return signal is not None and signal.requested


def read_only_claim(tool: Any) -> Literal["own", "remote"] | None:
    """Who says that ``tool`` only reads: its own code, a remote server, nobody.

    A remote server's claim is a hint, not a fact (see
    ``ToolMetadata.mcp_write_hint``). A declaration that cannot be read counts
    as none: this runs while a call is being cancelled, where an error would
    take the place of the cancellation.
    """
    try:
        metadata = getattr(tool, "metadata", None)
        if getattr(metadata, "read_only", None) is True:
            return "own"
        if getattr(metadata, "mcp_write_hint", None) == "read_only":
            return "remote"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read a tool's metadata: %s", type(exc).__name__)
    return None


def stopped_tool_wait(tool_name: Any, tool: Any) -> asyncio.Future[None] | None:
    """When the wait for a running call of a stopped turn ends.

    ``None`` means that the call is cut at once. A run delegated to an agent
    shares the signal, so its own calls are waited for there instead.
    """
    signal = active_turn_stop_signal.get()
    # Tested first: without such a stop no tool's declarations are read.
    if (
        signal is None
        or signal.tool_wait_over is None
        or is_agent_tool_name(tool_name)
        or read_only_claim(tool) is not None
    ):
        return None
    return signal.tool_wait_over
