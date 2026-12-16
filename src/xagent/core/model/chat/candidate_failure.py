"""Who an Auto call tells when a candidate fails or the call moves on.

The router logs each failure, but a log line is only useful to someone who can
read the server's logs. An agent run also wants it on the task's trace. The
model layer cannot import the agent layer, so the run registers a reporter here
for the length of the run, and the router reports to whichever is registered.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CandidateFailure:
    """A failed Auto candidate call, and the candidate the call then moved to.

    ``next_candidate`` and ``next_model`` are set only on the report of a move.
    ``error`` is already redacted and capped.
    """

    candidate: str
    model: str
    error_code: str
    error: str
    next_candidate: str | None = None
    next_model: str | None = None


CandidateFailureReporter = Callable[[CandidateFailure], Awaitable[None]]

# ``None`` outside an agent run. ``AgentRunner.run`` sets it.
candidate_failure_reporter: ContextVar[CandidateFailureReporter | None] = ContextVar(
    "candidate_failure_reporter", default=None
)


async def report_candidate_failure(failure: CandidateFailure) -> None:
    """Report ``failure`` to the current run, if there is one.

    Best effort: the caller is handling a provider error, and a report that
    cannot be made must not replace that error or stop the move. That includes
    an event write refused because the run lost its task. Such a run makes at
    most the rest of this call before its next strict event write ends it. One
    failed write in a healthy run must not cost it the next model.
    """
    reporter = candidate_failure_reporter.get()
    if reporter is None:
        return
    try:
        await reporter(failure)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        # By type only: a storage error's text can carry statement parameters.
        logger.warning(
            "Could not report the failure of Auto candidate %s (%s)",
            failure.candidate,
            type(exc).__name__,
        )
