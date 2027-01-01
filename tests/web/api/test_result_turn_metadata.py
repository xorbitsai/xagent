"""A result turn's ``user_message`` event says that it is not displayed.

The transcript row of such a turn carries ``display: "none"``, but the run that
starts for the turn emits the event without metadata. These tests emit the
event the way a starting run does, through the real task tracer, and check
every reader: the live frame, the socket replay, the public steps and the
conversation log.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from xagent.core.agent.context import ContextManager
from xagent.core.agent.runner import AgentRunner
from xagent.core.agent.tracing import TraceEventCallback
from xagent.web.api.conversation_logs import _serialize_trace_events
from xagent.web.api.v1._step_mapping import map_trace_events_to_public_steps
from xagent.web.api.websocket import _load_historical_stream_snapshot_sync
from xagent.web.models.chat_message import TaskChatMessage
from xagent.web.models.task import Task, TraceEvent
from xagent.web.models.task_execution_event import TaskExecutionEvent
from xagent.web.services import task_event_trace_handler
from xagent.web.services.message_metadata import validate_server_message_metadata
from xagent.web.services.result_turn import (
    RESULT_MESSAGE_METADATA,
    RESULT_TURN_PREFIX,
)
from xagent.web.tracing import create_task_tracer

from .conftest import _admin_headers, _direct_db_session
from .test_conversation_logs import _create_task_row, _user_id

pytestmark = [pytest.mark.usefixtures("_test_db"), pytest.mark.asyncio]

HIDDEN = dict(RESULT_MESSAGE_METADATA)
RESULT_TURN_ID = f"{RESULT_TURN_PREFIX}7:0"


@pytest.fixture(params=["true", "false"], ids=["async_writer", "sync_writer"])
def trace_writer(request: pytest.FixtureRequest, monkeypatch: Any) -> None:
    monkeypatch.setenv("XAGENT_ASYNC_TRACE_DB_ENABLED", request.param)


@pytest.fixture
def frames(monkeypatch: Any) -> list[dict[str, Any]]:
    published: list[dict[str, Any]] = []

    async def _publish(frame: dict[str, Any], _task_id: int) -> None:
        published.append(frame)

    monkeypatch.setattr(task_event_trace_handler, "publish_task_event", _publish)
    monkeypatch.setattr(task_event_trace_handler, "task_has_audience", lambda _id: True)
    return published


@pytest.fixture
def lookups(monkeypatch: Any) -> list[str]:
    """Turn ids whose transcript row was looked up."""
    seen: list[str] = []
    needs = task_event_trace_handler.result_turn_needs_metadata

    def _record(event_type: str, data: Any) -> bool:
        needed = needs(event_type, data)
        if needed:
            seen.append(data["turn_id"])
        return needed

    monkeypatch.setattr(task_event_trace_handler, "result_turn_needs_metadata", _record)
    return seen


def _task_with_turn(turn_id: str, metadata: dict[str, Any] | None) -> int:
    _admin_headers()
    user_id = _user_id("admin")
    task_id = _create_task_row(user_id=user_id, title="Plan")
    other_task_id = _create_task_row(user_id=user_id, title="Other")
    with _direct_db_session() as db:
        # Newer rows of another turn and of another task must not be picked.
        for row_task_id, row_turn_id, row_metadata in (
            (task_id, turn_id, metadata),
            (task_id, "another-turn", {"kind": "another_turn"}),
            (other_task_id, turn_id, {"kind": "another_task"}),
        ):
            db.add(
                TaskChatMessage(
                    task_id=row_task_id,
                    user_id=user_id,
                    role="user",
                    content="message text",
                    message_type="user_message",
                    turn_id=row_turn_id,
                    message_metadata=row_metadata,
                )
            )
            db.flush()
        db.commit()
    return task_id


async def _start_run(task_id: int, turn_id: str) -> None:
    """The part of a run start that emits the first ``user_message`` event."""
    manager = ContextManager()
    runner = AgentRunner(SimpleNamespace(llm=None), context_manager=manager)
    context = manager.create_context(str(task_id))
    runner._merge_context_metadata(context, {"turn_id": turn_id})
    context.add_user_message(
        "message text", metadata=runner._initial_user_message_metadata(context)
    )
    await TraceEventCallback().on_run_start(
        runner=SimpleNamespace(tracer=create_task_tracer(task_id)), context=context
    )


def _user_messages(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e["data"] for e in events if e.get("event_type") == "user_message"]


def _stored(task_id: int) -> list[dict[str, Any]]:
    with _direct_db_session() as db:
        rows = db.query(TraceEvent).filter(
            TraceEvent.task_id == task_id, TraceEvent.event_type == "user_message"
        )
        return [dict(row.data) for row in rows]


async def test_the_shared_metadata_is_valid_server_metadata() -> None:
    assert validate_server_message_metadata(HIDDEN) == HIDDEN


async def test_every_reader_sees_the_result_turn_metadata(
    trace_writer: None, frames: list[dict[str, Any]]
) -> None:
    task_id = _task_with_turn(RESULT_TURN_ID, HIDDEN)
    await _start_run(task_id, RESULT_TURN_ID)

    assert [data["metadata"] for data in _user_messages(frames)] == [HIDDEN]
    assert [data["metadata"] for data in _stored(task_id)] == [HIDDEN]
    snapshot = _load_historical_stream_snapshot_sync(
        task_id, actor_user_id=_user_id("admin"), actor_is_admin=True
    )
    assert snapshot is not None
    replayed = {d["turn_id"]: d for d in _user_messages(snapshot.events)}
    assert replayed[RESULT_TURN_ID]["metadata"] == HIDDEN
    with _direct_db_session() as db:
        rows = db.query(TraceEvent).filter(TraceEvent.task_id == task_id).all()
        assert map_trace_events_to_public_steps(rows) == []
        assert _user_messages(_serialize_trace_events(db, task_id)) == []


async def test_an_ordinary_turn_is_not_looked_up(
    trace_writer: None,
    frames: list[dict[str, Any]],
    lookups: list[str],
) -> None:
    # The row's metadata would be copied if the turn were looked up.
    task_id = _task_with_turn("turn-1", HIDDEN)
    await _start_run(task_id, "turn-1")

    assert len(_user_messages(frames)) == len(_stored(task_id)) == 1
    assert "metadata" not in _user_messages(frames)[0]
    assert "metadata" not in _stored(task_id)[0]
    assert lookups == []


async def test_metadata_already_on_the_event_is_kept(
    trace_writer: None,
    frames: list[dict[str, Any]],
    lookups: list[str],
) -> None:
    own = {"display": "none", "kind": "interaction_settled", "interaction_id": "i-1"}
    task_id = _task_with_turn(RESULT_TURN_ID, HIDDEN)
    manager = ContextManager()
    context = manager.create_context(str(task_id))
    context.add_user_message("original")
    runner = AgentRunner(
        SimpleNamespace(llm=None),
        tracer=SimpleNamespace(
            load_latest_checkpoint=AsyncMock(return_value=None), checkpoint=AsyncMock()
        ),
        context_manager=manager,
    )
    await runner.inject_user_message(
        str(task_id), "[settled]", turn_id=RESULT_TURN_ID, message_metadata=own
    )
    await TraceEventCallback().on_user_message_posted(
        runner=SimpleNamespace(tracer=create_task_tracer(task_id)),
        context=context,
        message=context.messages[-1],
    )

    assert [data["metadata"] for data in _user_messages(frames)] == [own]
    assert [data["metadata"] for data in _stored(task_id)] == [own]
    assert lookups == []


async def test_the_live_frame_is_dropped_when_the_row_cannot_be_read(
    frames: list[dict[str, Any]], monkeypatch: Any
) -> None:
    task_id = _task_with_turn(RESULT_TURN_ID, HIDDEN)

    def _fail(*_args: Any) -> None:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(
        task_event_trace_handler.TaskEventTraceHandler, "_result_turn_metadata", _fail
    )
    await _start_run(task_id, RESULT_TURN_ID)

    assert _user_messages(frames) == []


async def test_the_event_is_not_stored_when_the_row_cannot_be_read(
    trace_writer: None, frames: list[dict[str, Any]], monkeypatch: Any
) -> None:
    task_id = _task_with_turn(RESULT_TURN_ID, HIDDEN)

    def _fail(*_args: Any) -> None:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(
        task_event_trace_handler, "result_turn_user_message_metadata", _fail
    )
    await _start_run(task_id, RESULT_TURN_ID)

    assert _stored(task_id) == []
    # The replay falls back to the transcript row, which is not displayed.
    snapshot = _load_historical_stream_snapshot_sync(
        task_id, actor_user_id=_user_id("admin"), actor_is_admin=True
    )
    assert snapshot is not None
    replayed = {d["turn_id"]: d for d in _user_messages(snapshot.events)}
    assert replayed[RESULT_TURN_ID]["metadata"] == HIDDEN


async def test_an_authoritative_handler_does_not_look_the_row_up(
    lookups: list[str],
) -> None:
    task_id = _task_with_turn(RESULT_TURN_ID, HIDDEN)
    with _direct_db_session() as db:
        db.query(Task).filter(Task.id == task_id).update(
            {Task.conversation_storage_version: 2}
        )
        db.commit()
    await _start_run(task_id, RESULT_TURN_ID)

    with _direct_db_session() as db:
        facts = db.query(TaskExecutionEvent).filter(
            TaskExecutionEvent.task_id == task_id
        )
        assert facts.count() == 1
    assert lookups == []
