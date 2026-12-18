"""Record the tool calls that a stop of one turn cuts.

An external-scope cancel ends the run the way every cancel does: the run's
coroutine is cancelled at once. Without more, a tool call it was waiting for
keeps a start event with no end. A stop marks the turn first. Each call whose
wait the cancel then ends writes its own end event on its way out, before the
cancellation goes on: a call cut while it ran says that its outcome is
unknown, and a call that had already finished keeps its real outcome.

Until the cancel reaches a part of the run, that part goes on exactly as it
does when it is cancelled without a stop. The mark itself changes two things
besides the records:

- A call that a pause had already cut ends with the stop's cancellation
  instead of being handed back as a pause. The run is cancelled rather than
  left to resume, and the call gets one end event, not a pause's and a
  stop's.
- The mark is never cleared. If a tool swallows the stop's cancellation and
  the run goes on, the turn still counts as stopped: a later pause that cuts
  a tool wait ends as a cancellation, and a call cut later by any cancel is
  recorded with an unknown outcome. A later pause anywhere else, such as
  during a model call, is still a pause the run can resume from. The cancel
  waits for the continued run to end, and cancels it again if it outlasts
  the cancel's wait. If that run completes, fails or pauses first, the
  cancel finds the task changed and is rejected as stale, as it is without
  a stop; if it ends cancelled, the cancel takes that settlement as its own.

Each trace handler gets at most ``STOP_RECORD_HANDLER_TIMEOUT_SECONDS``
with the end event a stop writes, so a client that stops reading cannot hold
the stop. Storing the event has no time limit: an event writer stores it
before any handler runs, and without one the default trace store, itself a
handler, finishes its insert before it lets the cancellation through.

A stop is not a pause: ``PatternRuntime.request_interrupt`` unwinds the run to
a resumable result, a stop never does.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass

# Stored with the cut call and shown as its step's error.
STOP_CUT_UNKNOWN_MESSAGE = (
    "Stopped by the user while this call was still running; "
    "whether it took effect is unknown."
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
    failed write either; a default-store insert that outlasts that limit
    and then fails is logged only as that cancellation.
    Event-loop thread only.
    """

    requested: bool = False
    end_event_attempts: int = 0
    end_event_failures: int = 0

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
