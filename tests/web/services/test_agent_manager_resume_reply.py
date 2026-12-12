"""``execute_task(resume_reply=...)`` resumes through the shared reply-resume path."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.web.api.test_durable_message_resume_contention import _live_task, _user
from xagent.core.agent.runner import (
    UserMessageInjectionOutcome,
    UserMessageInjectionRejectedError,
)
from xagent.web.models.chat_message import TaskChatMessage
from xagent.web.models.database import Base, get_db, get_engine, init_db
from xagent.web.models.task import Task, TaskStatus
from xagent.web.services import task_execution as task_execution_service
from xagent.web.services.agent_service_manager import (
    AgentServiceManager,
    ResumeCheckpointMissingError,
    ResumeReply,
    ResumeReplyNotAcceptedError,
)
from xagent.web.services.chat_history_service import (
    DELIVERY_COMPLETED,
    DELIVERY_PENDING,
)
from xagent.web.services.task_interaction_close import ActiveInteractionFound

FRESH = UserMessageInjectionOutcome.POSTED_FRESH
REPLAY = UserMessageInjectionOutcome.POSTED_REPLAY
TURN_ID = "reply-turn"
REPLY = ResumeReply(
    execution_message="approve", display_message="Approve", turn_id=TURN_ID
)
DONE = {"success": True, "status": "completed", "output": "done", "metadata": {}}


@pytest.fixture()
def db_session(tmp_path):
    init_db(db_url=f"sqlite:///{tmp_path / 'resume_reply.db'}")
    db = next(get_db())
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=get_engine())


def _waiting_task(db, status: TaskStatus = TaskStatus.WAITING_FOR_USER) -> int:
    owner = _user(db, f"reply-owner-{status.value}")
    task = _live_task(db, int(owner.id))
    task.status = status
    task.control_state = status.value
    task.runner_id = None
    task.lease_expires_at = None
    db.add(
        TaskChatMessage(
            task_id=int(task.id),
            user_id=int(owner.id),
            role="user",
            message_type="user_message",
            content="approve",
            turn_id=TURN_ID,
            delivery_status=DELIVERY_PENDING,
        )
    )
    db.commit()
    return int(task.id)


def _agent(posted: Any = FRESH, resumed: Any = DONE) -> MagicMock:
    agent = MagicMock()
    agent.post_user_message = AsyncMock(return_value=posted)
    agent.resume_execution_by_id = AsyncMock(return_value=resumed)
    return agent


class _Env:
    def __init__(self) -> None:
        self.events = AsyncMock()
        self.close = MagicMock()


async def _resume(db, task_id: int, agent: MagicMock, env: _Env | None = None) -> Any:
    env = env or _Env()
    manager = AgentServiceManager()
    with (
        patch.object(
            task_execution_service,
            "background_task_manager",
            task_execution_service.BackgroundTaskManager(),
        ),
        patch.object(task_execution_service, "publish_task_event", env.events),
        patch.object(
            task_execution_service,
            "active_interaction_id_sync",
            return_value=ActiveInteractionFound(interaction_id=7),
        ),
        patch.object(
            task_execution_service, "close_legacy_resume_interaction_sync", env.close
        ),
        patch(
            "xagent.web.services.task_event_display.publish_task_result",
            AsyncMock(),
        ),
        patch.object(manager, "_acquire_sandbox_task", new=AsyncMock()),
        patch.object(manager, "_release_sandbox_task", new=AsyncMock()),
    ):
        return await manager.execute_task(
            agent_service=agent,
            task="unused",
            task_id=str(task_id),
            db_session=None,
            resume_reply=REPLY,
        )


def _row(db, task_id: int) -> Task:
    db.expire_all()
    return db.get(Task, task_id)


def _delivery(db, task_id: int) -> str:
    db.expire_all()
    row = db.query(TaskChatMessage).filter_by(task_id=task_id, turn_id=TURN_ID).one()
    return str(row.delivery_status)


@pytest.mark.asyncio
async def test_fresh_reply_resumes_closes_the_interaction_and_marks_delivery(
    db_session,
):
    task_id = _waiting_task(db_session)
    agent = _agent()
    env = _Env()

    result = await _resume(db_session, task_id, agent, env)

    assert result["status"] == "completed"
    assert agent.post_user_message.await_args.kwargs["request_interrupt"] is False
    assert agent.resume_execution_by_id.await_args.kwargs["metadata"]["run_id"] == (
        "live-run"
    )
    env.close.assert_called_once_with(
        task_id=task_id, run_id="live-run", interaction_id=7
    )
    assert "task_resumed" in [c.args[0].get("type") for c in env.events.await_args_list]
    assert _delivery(db_session, task_id) == DELIVERY_COMPLETED
    assert _row(db_session, task_id).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_replay_on_a_waiting_task_resumes_without_closing(db_session):
    task_id = _waiting_task(db_session)
    env = _Env()

    await _resume(db_session, task_id, _agent(posted=REPLAY), env)

    env.close.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("ended", [TaskStatus.COMPLETED, TaskStatus.FAILED])
async def test_a_replay_on_an_ended_task_is_refused_and_runs_nothing(db_session, ended):
    task_id = _waiting_task(db_session, ended)
    agent = _agent(posted=REPLAY)

    with pytest.raises(ResumeReplyNotAcceptedError):
        await _resume(db_session, task_id, agent)

    agent.post_user_message.assert_not_awaited()
    agent.resume_execution_by_id.assert_not_awaited()
    assert _row(db_session, task_id).status == ended


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", [TaskStatus.WAITING_FOR_USER, TaskStatus.PAUSED])
async def test_a_reply_proven_not_written_restores_the_prior_status(db_session, prior):
    task_id = _waiting_task(db_session, prior)
    agent = _agent()
    agent.post_user_message.side_effect = UserMessageInjectionRejectedError(
        "not written"
    )

    with pytest.raises(ResumeReplyNotAcceptedError):
        await _resume(db_session, task_id, agent)

    agent.resume_execution_by_id.assert_not_awaited()
    assert _row(db_session, task_id).status == prior


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "posted",
    [
        UserMessageInjectionOutcome.REJECTED_RETRYABLE,
        UserMessageInjectionOutcome.OUTCOME_UNKNOWN,
    ],
)
async def test_a_fenced_or_unknown_reply_pauses_the_task_without_failing_it(
    db_session, posted
):
    task_id = _waiting_task(db_session)
    agent = _agent(posted=posted)

    with pytest.raises(Exception):
        await _resume(db_session, task_id, agent)

    agent.resume_execution_by_id.assert_not_awaited()
    assert _row(db_session, task_id).status == TaskStatus.PAUSED


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", [TaskStatus.WAITING_FOR_USER, TaskStatus.PAUSED])
@pytest.mark.parametrize("missing", ["not_posted", "no_resume"])
async def test_a_missing_checkpoint_restores_the_task_and_never_starts_over(
    db_session, prior, missing
):
    task_id = _waiting_task(db_session, prior)
    agent = (
        _agent(posted=UserMessageInjectionOutcome.NOT_POSTED)
        if missing == "not_posted"
        else _agent(resumed=None)
    )

    with pytest.raises(ResumeCheckpointMissingError):
        await _resume(db_session, task_id, agent)

    assert not agent.execute_task.called
    assert _row(db_session, task_id).status == prior


@pytest.mark.asyncio
async def test_the_reply_needs_a_task_id():
    with pytest.raises(ValueError, match="task_id"):
        await AgentServiceManager().execute_task(
            agent_service=MagicMock(), task="x", resume_reply=REPLY
        )


@pytest.mark.asyncio
async def test_without_a_reply_the_shared_path_is_not_used():
    agent = MagicMock()
    agent.execute_task = AsyncMock(return_value={"success": True})
    shared = AsyncMock()
    with patch.object(task_execution_service, "resume_task_with_reply", shared):
        result = await AgentServiceManager().execute_task(
            agent_service=agent, task="hello", context={}
        )

    assert result == {"success": True}
    shared.assert_not_awaited()
    agent.execute_task.assert_awaited_once()
