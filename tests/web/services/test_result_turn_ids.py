"""A turn id reserved for result turns is usable by the server only.

Two places enforce it: the transcript, for the turn id a user row is stored
under, and the command table, for the id a command is stored under. The entry
points before them only make the refusal clear to the sender.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.orm import sessionmaker

from tests.web.services.task_database_shared import (  # noqa: F401
    engine,
    factory_fixture,
    shared_fixture,
)
from xagent.web.api.websocket import (
    ClientVisibleValidationError,
    _enqueue_websocket_task_command,
)
from xagent.web.models.chat_message import TaskChatMessage
from xagent.web.models.task import Task, TaskStatus
from xagent.web.models.task_command import TaskExecutionCommand
from xagent.web.models.task_execution_event import TaskExecutionEvent
from xagent.web.models.user import User
from xagent.web.services import (
    external_task_input,
    live_input_command,
    task_command_execution,
)
from xagent.web.services.chat_history_service import (
    claim_user_message_delivery_no_commit,
    persist_user_message,
    persist_user_message_no_commit,
)
from xagent.web.services.client_error_messages import ClientErrorCode
from xagent.web.services.result_turn import (
    RESULT_MESSAGE_METADATA,
    ReservedTurnIdError,
)
from xagent.web.services.task_command_transport import (
    ClaimedTaskCommand,
    TaskCommandKind,
    TaskCommandRejected,
    enqueue_task_command,
)
from xagent.web.services.task_orchestrator import (
    TaskTurnError,
    TaskTurnOrchestrator,
    TaskTurnPayload,
)

RESULT_ID = "subagent-batch:9:0"
RESULT_METADATA = dict(RESULT_MESSAGE_METADATA)
SERVER = {"message_metadata": RESULT_METADATA}


def _task(
    factory: sessionmaker, status: TaskStatus = TaskStatus.RUNNING
) -> tuple[int, int]:
    with factory() as db:
        user = User(username="owner", password_hash="unused")
        db.add(user)
        db.flush()
        task = Task(
            user_id=user.id, title="t", description="t", status=status, run_id="run-1"
        )
        db.add(task)
        db.commit()
        return task.id, user.id


def _state(factory: sessionmaker, task_id: int) -> tuple[Any, ...]:
    with factory() as db:
        task = db.get(Task, task_id)
        return (
            task.status,
            task.run_id,
            task.state_version,
            db.query(TaskChatMessage).filter_by(task_id=task_id).count(),
            db.query(TaskExecutionCommand).filter_by(task_id=task_id).count(),
        )


@pytest.mark.parametrize("storage_version", [1, 2])
@pytest.mark.parametrize(
    ("write", "turn_id", "extra", "stored"),
    [
        (persist_user_message, RESULT_ID, {}, False),
        (persist_user_message_no_commit, RESULT_ID, {}, False),
        (persist_user_message_no_commit, "client-id", SERVER, False),
        (persist_user_message_no_commit, RESULT_ID, SERVER, True),
        (claim_user_message_delivery_no_commit, RESULT_ID, {}, False),
        (claim_user_message_delivery_no_commit, "client-id", SERVER, False),
        (claim_user_message_delivery_no_commit, RESULT_ID, SERVER, True),
    ],
)
def test_the_transcript_refuses_half_a_result_turn(
    factory: sessionmaker,
    storage_version: int,
    write: Any,
    turn_id: str,
    extra: dict[str, Any],
    stored: bool,
) -> None:
    task_id, owner_id = _task(factory)
    with factory() as db:
        db.get(Task, task_id).conversation_storage_version = storage_version
        db.commit()
        if stored:
            write(db, task_id, owner_id, "hi", turn_id=turn_id, **extra)
        else:
            with pytest.raises(ReservedTurnIdError):
                write(db, task_id, owner_id, "hi", turn_id=turn_id, **extra)
        db.commit()
    with factory() as db:
        assert db.query(TaskChatMessage).count() == int(stored)
        assert db.query(TaskExecutionEvent).count() == int(
            stored and storage_version == 2
        )


def _append(
    factory: sessionmaker,
    task_id: int,
    owner_id: int,
    turn_id: str,
    metadata: dict[str, Any] | None,
) -> None:
    with factory() as db:
        TaskTurnOrchestrator.claim_append_turn_no_commit(
            db,
            task_id=task_id,
            task_owner_user_id=owner_id,
            payload=TaskTurnPayload(
                transcript_message="hello", turn_id=turn_id, message_metadata=metadata
            ),
        )
        db.commit()


@pytest.mark.parametrize(
    ("turn_id", "metadata", "accepted"),
    [
        ("client-id", None, True),
        (RESULT_ID, None, False),
        (RESULT_ID, {"kind": "other"}, False),
        ("client-id", RESULT_METADATA, False),
        (RESULT_ID, RESULT_METADATA, True),
    ],
)
def test_turn_acceptance(
    factory: sessionmaker,
    shared: bool,
    turn_id: str,
    metadata: dict[str, Any] | None,
    accepted: bool,
) -> None:
    task_id, owner_id = _task(factory, TaskStatus.COMPLETED)
    before = _state(factory, task_id)
    if accepted:
        _append(factory, task_id, owner_id, turn_id, metadata)
        assert _state(factory, task_id)[3] == before[3] + 1
        return
    with pytest.raises(TaskTurnError, match="reserved_turn_id"):
        _append(factory, task_id, owner_id, turn_id, metadata)
    assert _state(factory, task_id) == before


def test_a_first_turn_cannot_take_a_reserved_id(
    factory: sessionmaker, shared: bool
) -> None:
    task_id, owner_id = _task(factory, TaskStatus.PENDING)
    before = _state(factory, task_id)
    with factory() as db, pytest.raises(TaskTurnError, match="reserved_turn_id"):
        TaskTurnOrchestrator.claim_created_turn_no_commit(
            db,
            task_id=task_id,
            task_owner_user_id=owner_id,
            payload=TaskTurnPayload(transcript_message="hello", turn_id=RESULT_ID),
        )
    assert _state(factory, task_id) == before


@pytest.mark.parametrize(
    ("kind", "command_id"),
    [
        (TaskCommandKind.MESSAGE, RESULT_ID),
        (TaskCommandKind.MESSAGE, f" {RESULT_ID}"),
        (TaskCommandKind.RESUME_INPUT, RESULT_ID),
        (TaskCommandKind.PAUSE, RESULT_ID),
        (TaskCommandKind.RESUME, RESULT_ID),
        (TaskCommandKind.CANCEL, RESULT_ID),
        # A START that does not open a result turn.
        (TaskCommandKind.START, RESULT_ID),
    ],
)
def test_no_other_command_can_hold_a_result_turns_id(
    factory: sessionmaker, shared: bool, kind: TaskCommandKind, command_id: str
) -> None:
    task_id, owner_id = _task(factory, TaskStatus.COMPLETED)
    before = _state(factory, task_id)
    # Metadata in the payload does not turn another command into a START.
    payload = {} if kind is TaskCommandKind.START else dict(SERVER)
    with factory() as db, pytest.raises(ReservedTurnIdError):
        enqueue_task_command(
            db,
            task_id=task_id,
            actor_user_id=owner_id,
            command_id=command_id,
            kind=kind,
            payload=payload,
        )
    assert _state(factory, task_id) == before

    _append(factory, task_id, owner_id, RESULT_ID, RESULT_METADATA)
    with factory() as db:
        assert db.query(TaskChatMessage).one().turn_id == RESULT_ID
        starts = db.query(TaskExecutionCommand).all()
        assert [(s.command_id, s.kind) for s in starts] == (
            [(RESULT_ID, "start")] if shared else []
        )


def _message_command(task_id: int, owner_id: int, **payload: Any) -> ClaimedTaskCommand:
    return ClaimedTaskCommand(
        id=1,
        task_id=task_id,
        actor_user_id=owner_id,
        command_id=RESULT_ID,
        kind=TaskCommandKind.MESSAGE,
        payload={"message": "hi", **payload},
        target_run_id="run-1",
        attempt_count=1,
    )


@pytest.mark.asyncio
async def test_a_message_to_a_running_task_is_rejected_as_invalid(
    factory: sessionmaker, shared: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such a message is offered to the run and never passes turn acceptance."""
    task_id, owner_id = _task(factory)
    before = _state(factory, task_id)
    replies: list[dict[str, Any]] = []

    async def reply(frame: dict[str, Any]) -> None:
        replies.append(frame)

    published = AsyncMock()
    monkeypatch.setattr(task_command_execution, "command_reply", lambda *_: reply)
    monkeypatch.setattr(task_command_execution, "publish_task_event", published)

    # A rejection ends the command; any other error would be retried.
    with pytest.raises(TaskCommandRejected):
        await task_command_execution._execute_durable_task_command(
            _message_command(task_id, owner_id, client_message_id=RESULT_ID)
        )

    assert [frame["error_code"] for frame in replies] == ["invalid_message"]
    published.assert_not_awaited()
    assert _state(factory, task_id) == before


@pytest.mark.asyncio
async def test_a_live_message_is_refused_before_the_run_sees_it(
    factory: sessionmaker, shared: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_id, owner_id = _task(factory)
    before = _state(factory, task_id)
    published = AsyncMock()
    monkeypatch.setattr(live_input_command, "publish_task_event", published)
    monkeypatch.setattr(live_input_command, "registered_live_input_host", MagicMock())
    monkeypatch.setattr(live_input_command, "get_agent_manager", MagicMock())

    result = await task_command_execution._execute_durable_task_command(
        _message_command(task_id, owner_id, scope="live_input", turn_id=f" {RESULT_ID}")
    )
    await asyncio.gather(*list(live_input_command._background))

    assert result == {"result": "refused"}
    live_input_command.get_agent_manager.assert_not_called()
    assert published.await_args.args[0]["reason"] == "refused"
    assert _state(factory, task_id) == before


@pytest.mark.asyncio
async def test_an_external_answer_that_cannot_be_stored_ends_its_command(
    factory: sessionmaker, shared: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The host names the turn itself; the refusal comes from the write."""
    task_id, owner_id = _task(factory)
    before = _state(factory, task_id)

    async def host(command: ClaimedTaskCommand) -> None:
        with factory() as db:
            claim_user_message_delivery_no_commit(
                db, task_id, owner_id, "hi", turn_id=command.payload["turn_id"]
            )

    monkeypatch.setattr(
        external_task_input, "registered_external_task_input_executor", lambda: host
    )
    with pytest.raises(TaskCommandRejected) as error:
        await task_command_execution._execute_durable_task_command(
            _message_command(task_id, owner_id, scope="external", turn_id=RESULT_ID)
        )
    assert error.value.reason == "reserved_turn_id"
    assert _state(factory, task_id) == before


@pytest.mark.asyncio
async def test_a_client_frame_with_a_reserved_id_gets_a_client_error() -> None:
    with pytest.raises(ClientVisibleValidationError, match="reserved") as error:
        await _enqueue_websocket_task_command(
            task_id=1,
            message_data={"user": SimpleNamespace(id=7, is_admin=False)},
            kind=TaskCommandKind.MESSAGE,
            command_id=RESULT_ID,
        )
    assert error.value.error_code is ClientErrorCode.INVALID_MESSAGE
