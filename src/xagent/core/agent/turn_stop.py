"""Record the tool calls that a stop of one turn cuts.

An external-scope cancel ends the run the way every cancel does: the run's
coroutine is cancelled at once. Without more, a tool call it was waiting for
keeps a start event with no end. A stop marks the turn first. Each call that
the cancel then cuts writes its own end event on its way out, saying that its
outcome is unknown, before the cancellation goes on. And the runtime admits no
new work once the turn is marked (``PatternRuntime._raise_if_stopped``).

A stop is not a pause: ``PatternRuntime.request_interrupt`` unwinds the run to
a resumable result, a stop never does.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

# Stored with the cut call and shown as its step's error.
STOP_CUT_UNKNOWN_MESSAGE = (
    "Stopped by the user while this call was still running; "
    "whether it took effect is unknown."
)


@dataclass
class TurnStopSignal:
    """The stop request of one turn, shared by every runtime that works on it.

    ``requested`` is set just before the run is cancelled. A cancellation seen
    while it is set comes from the stop, so a cut call records itself and no
    work is admitted any more. The counts are for the stop's log line.
    Event-loop thread only.
    """

    requested: bool = False
    cut_calls_recorded: int = 0
    cut_call_record_failures: int = 0

    def request(self) -> None:
        self.requested = True


# Set inside the run's own coroutine, so everything the run starts inherits it.
active_turn_stop_signal: ContextVar[TurnStopSignal | None] = ContextVar(
    "active_turn_stop_signal", default=None
)


def stop_requested() -> bool:
    """Whether the turn this coroutine works for has been stopped."""
    signal = active_turn_stop_signal.get()
    return signal is not None and signal.requested


def tool_call_stop_key(tool_call: dict[str, Any] | None) -> str | None:
    """The identity a cut call is recorded under; ``None`` records nothing.

    ``invocation_id`` comes first because a provider can repeat its own ``id``.
    """
    if tool_call is None:
        return None
    key = tool_call.get("invocation_id") or tool_call.get("id")
    return str(key) if key else None
