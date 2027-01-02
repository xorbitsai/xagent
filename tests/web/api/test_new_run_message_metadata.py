"""The metadata of a turn's message reaches the run that the turn starts.

A turn can store server metadata on its message, for example ``display:
"none"``. These tests start the run through the real turn and execution path,
with a scripted model, and check every place that shows the ``user_message``
event: the live frame, the stored event, the socket replay, the public steps
and the conversation log.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Iterator
from unittest.mock import AsyncMock, patch

import pytest

from tests.shared.db_teardown import drop_all_tables
from tests.web.api.test_fresh_message_ended_run import (
    _end_run_directly,
    _expired_running_task,
    _live_control_environment,
    _message_command,
    _user,
    recording_reply,
)
from xagent.core.agent.service import AgentService
from xagent.web.api.conversation_logs import _serialize_trace_events
from xagent.web.api.v1._step_mapping import map_trace_events_to_public_steps
from xagent.web.api.websocket import _load_historical_stream_snapshot_sync
from xagent.web.models.chat_message import TaskChatMessage
from xagent.web.models.database import (
    get_db,
    get_engine,
    get_session_local,
    init_db,
)
from xagent.web.models.task import TaskStatus, TraceEvent
from xagent.web.models.task_command import TaskExecutionCommand
from xagent.web.services import (
    agent_service_manager,
    task_event_trace_handler,
)
from xagent.web.services import task_execution_controller as controller_module
from xagent.web.services import (
    task_orchestrator,
)
from xagent.web.services.message_metadata import new_run_message_metadata
from xagent.web.services.task_command_execution import execute_durable_task_command
from xagent.web.services.task_command_transport import (
    COMMAND_PROCESSING,
    TaskCommandKind,
    enqueue_task_command,
)
from xagent.web.services.task_execution import ResumeReservationOutcome
from xagent.web.services.task_execution_controller import TaskControlState
from xagent.web.services.task_orchestrator import (
    TaskTurnOrchestrator,
    TaskTurnPayload,
    TurnKind,
)
from xagent.web.tracing import create_task_tracer

# Re-exported fixture.
recording_reply = recording_reply

HIDDEN = {"display": "none", "kind": "background_note"}
SETTLED = {"display": "none", "kind": "connector_settled", "interaction_id": "i-1"}
RUN_TIMEOUT = 60


class _ScriptedModel:
    model_name = "scripted"
    supports_forced_tool_choice = True

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def chat(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        answer = {
            "response_language": "English",
            "answer": "ok",
            "outcome": "completed",
        }
        return {"tool_calls": [{"id": "f", "name": "final_answer", "args": answer}]}


@pytest.fixture
def db_session(tmp_path: Any) -> Iterator[Any]:
    init_db(db_url=f"sqlite:///{tmp_path / 'new_run_message_metadata.db'}")
    db = next(get_db())
    try:
        yield db
    finally:
        db.close()
        drop_all_tables(get_engine())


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
def model() -> _ScriptedModel:
    return _ScriptedModel()


@pytest.fixture
def agent_runtime(model: _ScriptedModel) -> Iterator[None]:
    """The real execution path; only the agent's assembly and model are scripted."""
    manager = agent_service_manager.AgentServiceManager()

    async def _agent(task_id: int | str, *_args: Any, **_kwargs: Any) -> AgentService:
        return AgentService(
            name="scripted",
            id=str(task_id),
            pattern="react",
            llm=model,
            tools=[],
            enable_default_tools=False,
            enable_workspace=False,
            memory_enabled=False,
            skills_enabled=False,
            user_interaction_enabled=False,
            tracer=create_task_tracer(int(task_id)),
        )

    manager.get_agent_for_task = AsyncMock(side_effect=_agent)
    with patch.object(task_orchestrator, "_get_agent_manager", return_value=manager):
        yield


def _ended_task(db: Any) -> tuple[int, int]:
    owner = _user(db, "metadata-owner")
    task = _expired_running_task(db, int(owner.id))
    _end_run_directly(int(task.id), TaskStatus.COMPLETED)
    return int(task.id), int(owner.id)


async def _run_turn(
    task_id: int, owner_id: int, metadata: dict[str, Any] | None
) -> None:
    started = await TaskTurnOrchestrator.begin_turn(
        task_id=task_id,
        task_owner_user_id=owner_id,
        payload=TaskTurnPayload(
            transcript_message="message text",
            turn_id="turn-1",
            message_metadata=metadata,
        ),
        kind=TurnKind.APPEND,
    )
    await asyncio.wait_for(started.background_task, RUN_TIMEOUT)


def _user_messages(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e["data"] for e in events if e.get("event_type") == "user_message"]


def _stored(task_id: int) -> list[dict[str, Any]]:
    with get_session_local()() as db:
        rows = db.query(TraceEvent).filter(
            TraceEvent.task_id == task_id, TraceEvent.event_type == "user_message"
        )
        return [dict(row.data) for row in rows]


def _replayed(task_id: int, owner_id: int) -> list[dict[str, Any]]:
    snapshot = _load_historical_stream_snapshot_sync(
        task_id, actor_user_id=owner_id, actor_is_admin=True
    )
    assert snapshot is not None
    return _user_messages(snapshot.events)


def test_a_new_run_gets_display_and_kind_only() -> None:
    assert new_run_message_metadata(SETTLED) == {
        "display": "none",
        "kind": "connector_settled",
    }
    assert new_run_message_metadata({"interaction_id": "i-1"}) is None
    assert new_run_message_metadata({}) is None
    assert new_run_message_metadata(None) is None


@pytest.mark.asyncio
async def test_every_reader_sees_that_the_message_is_not_displayed(
    db_session: Any,
    trace_writer: None,
    agent_runtime: None,
    model: _ScriptedModel,
    frames: list[dict[str, Any]],
) -> None:
    task_id, owner_id = _ended_task(db_session)
    await _run_turn(task_id, owner_id, HIDDEN)

    assert [data["metadata"] for data in _user_messages(frames)] == [HIDDEN]
    assert [data["metadata"] for data in _stored(task_id)] == [HIDDEN]
    assert [data["metadata"] for data in _replayed(task_id, owner_id)] == [HIDDEN]
    with get_session_local()() as db:
        rows = db.query(TraceEvent).filter(TraceEvent.task_id == task_id).all()
        public = map_trace_events_to_public_steps(rows)
        assert "message text" not in json.dumps(public, default=str)
        assert _user_messages(_serialize_trace_events(db, task_id)) == []
    # The model gets the text, and nothing of the metadata.
    sent = json.dumps(model.calls, default=str)
    assert "message text" in sent
    assert HIDDEN["kind"] not in sent


@pytest.mark.asyncio
async def test_an_ordinary_message_gets_no_metadata(
    db_session: Any,
    trace_writer: None,
    agent_runtime: None,
    frames: list[dict[str, Any]],
) -> None:
    task_id, owner_id = _ended_task(db_session)
    await _run_turn(task_id, owner_id, None)

    live, stored = _user_messages(frames), _stored(task_id)
    assert len(live) == len(stored) == 1
    assert "metadata" not in live[0]
    assert "metadata" not in stored[0]


@pytest.mark.asyncio
async def test_a_settle_message_that_has_to_start_a_run_is_not_displayed(
    db_session: Any,
    recording_reply: Any,
    agent_runtime: None,
    model: _ScriptedModel,
    frames: list[dict[str, Any]],
) -> None:
    """The waiting run ends after the settle was accepted, before it resumes."""
    command_id = "settle:i-1:0"
    owner = _user(db_session, "metadata-owner")
    task = _expired_running_task(db_session, int(owner.id))
    task.status = TaskStatus.WAITING_FOR_USER
    task.control_state = TaskControlState.WAITING_FOR_USER.value
    db_session.add(
        TraceEvent(
            task_id=task.id,
            event_id="question-1",
            event_type="agent_message",
            timestamp=datetime.now(timezone.utc),
            data={
                "expect_response": True,
                "message_type": "question",
                "metadata": {"interaction_ids": ["i-1"]},
            },
        )
    )
    db_session.commit()
    task_id, owner_id = int(task.id), int(owner.id)
    command = _message_command(task, owner, command_id)
    payload = {
        **command.payload,
        "message": "[connector settled]",
        "message_metadata": SETTLED,
    }
    enqueued = enqueue_task_command(
        db_session,
        task_id=task_id,
        actor_user_id=owner_id,
        command_id=command_id,
        kind=TaskCommandKind.MESSAGE,
        payload=payload,
    )
    stored_command = db_session.get(TaskExecutionCommand, enqueued.command_id)
    stored_command.status = COMMAND_PROCESSING
    stored_command.attempt_count = 1
    db_session.commit()

    transition = controller_module.transition_task_control_state_sync
    schedule = task_orchestrator._schedule_bg
    runs: list[Any] = []

    def _end_then_transition(*args: Any, **kwargs: Any) -> Any:
        _end_run_directly(task_id, TaskStatus.COMPLETED)
        return transition(*args, **kwargs)

    def _schedule(**kwargs: Any) -> Any:
        runs.append(schedule(**kwargs))
        return runs[-1]

    with (
        _live_control_environment(outcome=ResumeReservationOutcome.RESERVED),
        patch.object(
            controller_module,
            "transition_task_control_state_sync",
            side_effect=_end_then_transition,
        ),
        patch.object(task_orchestrator, "_schedule_bg", side_effect=_schedule),
    ):
        await execute_durable_task_command(replace(command, payload=payload))
        assert len(runs) == 1
        await asyncio.wait_for(runs[0], RUN_TIMEOUT)

    on_event = {"display": "none", "kind": "connector_settled"}
    with get_session_local()() as db:
        row = db.query(TaskChatMessage).filter_by(task_id=task_id, role="user").one()
        assert row.message_metadata == SETTLED
    assert [data["metadata"] for data in _user_messages(frames)] == [on_event]
    assert [data["metadata"] for data in _stored(task_id)] == [on_event]
    assert [data["metadata"] for data in _replayed(task_id, owner_id)] == [on_event]
    assert "[connector settled]" in json.dumps(model.calls, default=str)
