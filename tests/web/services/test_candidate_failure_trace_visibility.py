"""An Auto call's failures are stored on the task and never sent to a user.

They name the model and the provider's error, so only the admin trace lookup may
show them. Both task storages are covered: rows in ``trace_events`` and facts in
``task_execution_events``.
"""

from __future__ import annotations

from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import sessionmaker

from tests.web.services.test_task_execution_event_store import engine as engine_fixture
from tests.web.services.test_task_execution_event_store import (
    task_id as task_id_fixture,
)
from xagent.core.agent.candidate_failure_trace import candidate_failure_trace_reporter
from xagent.core.agent.trace import Tracer
from xagent.core.model.chat.candidate_failure import CandidateFailure
from xagent.web.models.task import Task, TraceEvent
from xagent.web.models.task_execution_event import TaskExecutionEvent
from xagent.web.services import task_event_trace_handler as handler_module
from xagent.web.services.task_event_display import convert_display_event
from xagent.web.services.task_event_trace_handler import TaskEventTraceHandler
from xagent.web.tracing import create_task_tracer

engine = engine_fixture
task_id = task_id_fixture

FAILURE = CandidateFailure(
    candidate="deepseek",
    model="deepseek-v4.1-flash",
    error_code="timeout",
    error="Auto model deepseek gave no answer within 60s",
)
MOVE = CandidateFailure(
    candidate="deepseek",
    model="deepseek-v4.1-flash",
    error_code="timeout",
    error="Auto model deepseek gave no answer within 60s",
    next_candidate="haiku",
    next_model="claude-haiku-5-5",
)


@pytest.fixture
def published(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []

    async def publish(frame: dict[str, Any], _task_id: int) -> None:
        frames.append(frame)

    monkeypatch.setattr(handler_module, "publish_task_event", publish)
    monkeypatch.setattr(handler_module, "task_has_audience", lambda _task_id: True)
    return frames


@pytest.fixture(params=[1, 2], ids=["trace-events", "execution-events"])
def stored(request, engine, task_id, monkeypatch):
    """A session factory and task on each storage version."""
    monkeypatch.setenv("XAGENT_ASYNC_TRACE_DB_ENABLED", "false")
    factory = sessionmaker(engine)
    with factory() as db:
        db.get(Task, task_id).conversation_storage_version = request.param
        db.commit()
    monkeypatch.setattr("xagent.web.models.database._SessionLocal", factory)
    monkeypatch.setattr(
        "xagent.web.services.trace_handlers.get_db", lambda: iter([factory()])
    )
    monkeypatch.setattr("xagent.web.models.database.get_db", lambda: iter([factory()]))
    return factory, task_id, request.param


def _rows(factory, task_id: int, version: int) -> list[tuple[str, dict[str, Any]]]:
    with factory() as db:
        if version == 1:
            return [
                (str(row.event_type), row.data)
                for row in db.scalars(
                    sa.select(TraceEvent)
                    .where(TraceEvent.task_id == task_id)
                    .order_by(TraceEvent.id)
                )
            ]
        facts = list(
            db.scalars(
                sa.select(TaskExecutionEvent)
                .where(TaskExecutionEvent.task_id == task_id)
                .order_by(TaskExecutionEvent.sequence)
            )
        )
        # What replay would send for each fact.
        assert [convert_display_event(fact) for fact in facts] == [None] * len(facts)
        return [(str(fact.kind), fact.payload["data"]) for fact in facts]


@pytest.mark.asyncio
async def test_a_failure_and_a_move_are_stored_and_not_broadcast(
    stored, published: list[dict[str, Any]]
) -> None:
    factory, task_id, version = stored
    report = candidate_failure_trace_reporter(create_task_tracer(task_id), str(task_id))

    await report(FAILURE)
    await report(MOVE)

    failure = {
        "__audit_only__": True,
        "candidate": "deepseek",
        "model": "deepseek-v4.1-flash",
        "error_code": "timeout",
        "error": "Auto model deepseek gave no answer within 60s",
    }
    assert _rows(factory, task_id, version) == [
        ("llm_candidate_failed", failure),
        (
            "llm_candidate_failover",
            {
                **failure,
                "next_candidate": "haiku",
                "next_model": "claude-haiku-5-5",
            },
        ),
    ]
    assert published == []


@pytest.mark.asyncio
async def test_the_broadcast_check_sees_frames_that_are_sent(
    published: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The contrast: the same event without its audit-only mark is broadcast."""

    async def no_description(_self: TaskEventTraceHandler) -> None:
        return None

    monkeypatch.setattr(TaskEventTraceHandler, "_load_task_description", no_description)
    handler = TaskEventTraceHandler(7)

    class _Unmark:
        async def handle_event(self, event: Any) -> None:
            event.data = {
                key: value
                for key, value in event.data.items()
                if key != "__audit_only__"
            }
            await handler.handle_event(event)

    tracer = Tracer()
    tracer.add_handler(_Unmark())
    await candidate_failure_trace_reporter(tracer, "7")(FAILURE)

    assert [frame["event_type"] for frame in published] == ["llm_candidate_failed"]
