"""Puts an Auto call's failed candidates and moves on the run's trace.

Each event says which model failed, with what error, and, for a move, which
model the call went to next.

The events are always audit-only. They name the model and the provider's error,
which no end user should see. No view in this repository shows audit-only
events; an admin view built on it has to let these in by their stored names.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from ..model.chat.candidate_failure import CandidateFailure, CandidateFailureReporter
from .trace import TraceAction, TraceCategory, TraceEventType, TraceScope

# Stored as ``llm_candidate_failed`` and ``llm_candidate_failover``. Not a category
# of their own: a channel turn forwards its events to another process, and during
# a rolling deploy an older one could not read a category it does not know.
LLM_CANDIDATE_FAILED = TraceEventType(
    TraceScope.SYSTEM, TraceAction.ERROR, TraceCategory.LLM
)
LLM_CANDIDATE_FAILOVER = TraceEventType(
    TraceScope.SYSTEM, TraceAction.UPDATE, TraceCategory.LLM
)


def candidate_failure_trace_reporter(
    tracer: Any, task_id: str
) -> CandidateFailureReporter | None:
    """A reporter that records on ``tracer``, or ``None`` when it cannot."""
    trace_event = getattr(tracer, "trace_event", None)
    if not callable(trace_event):
        return None

    async def report(failure: CandidateFailure) -> None:
        moved = failure.next_candidate is not None
        await trace_event(
            LLM_CANDIDATE_FAILOVER if moved else LLM_CANDIDATE_FAILED,
            task_id=task_id,
            data={
                "__audit_only__": True,
                **{
                    key: value
                    for key, value in asdict(failure).items()
                    if value is not None
                },
            },
        )

    return report
