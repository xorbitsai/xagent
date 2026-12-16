"""A settled pause's ``task_info`` carries the task's models and pending question.

The client applies ``task_info`` over the task it holds, so a frame without
these fields reads there as a task with no model and nothing to answer: the
composer shows no model, and a connect card the run is waiting on renders as
no longer needed.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from xagent.web.models.database import (
    Base,
    get_db,
    get_engine,
    get_session_local,
    init_db,
)
from xagent.web.models.task import Task, TaskStatus
from xagent.web.models.user import User
from xagent.web.services import task_events
from xagent.web.services import task_execution as task_execution_service
from xagent.web.services.chat_history_service import persist_assistant_message
from xagent.web.services.task_execution import (
    _pause_task_info_fields_sync,
    background_task_manager,
    execute_resume_background,
    execute_task_background,
)
from xagent.web.services.task_lease_service import TaskLease
from xagent.web.services.task_setup_snapshot import (
    RuntimeUserFields,
    TaskSetupSnapshot,
    _TaskFields,
)

INTERACTIONS = [
    {
        "type": "connect_connector",
        "field": "connect",
        "interaction_id": "connect-1",
        "label": "Connect Gmail",
    }
]


@pytest.fixture()
def db_session(tmp_path):
    init_db(db_url=f"sqlite:///{tmp_path / 'pause_task_info_fields.db'}")
    db = next(get_db())
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=get_engine())


def _task(
    db, *, status: TaskStatus, lease: TaskLease | None = None
) -> tuple[User, Task]:
    owner = User(username="owner", password_hash="x")
    db.add(owner)
    db.commit()
    db.refresh(owner)
    task = Task(
        user_id=owner.id,
        title="t",
        description="d",
        status=status,
        execution_mode="balanced",
        source="sdk",
        model_name="test-model",
        compact_model_name="test-compact-model",
        conversation_storage_version=1,
        lease_attempt_id=lease.attempt_id if lease is not None else None,
        runner_id=lease.runner_id if lease is not None else None,
        run_id=lease.run_id if lease is not None else None,
    )
    db.add(task)
    db.commit()
    db.refresh(task)
    return owner, task


def _ask(task_id: int, owner_id: int) -> None:
    """Commit the question row, as the outbound handler does mid-run."""
    with get_session_local()() as db:
        persist_assistant_message(
            db,
            task_id,
            owner_id,
            "Connect Gmail to continue",
            message_type="question",
            interactions=INTERACTIONS,
        )
        db.commit()


def _task_info_frames(sink: AsyncMock) -> list[dict[str, Any]]:
    return [
        call.args[0]["data"]
        for call in sink.call_args_list
        if isinstance(call.args[0], dict)
        and call.args[0].get("event_type") == "task_info"
    ]


@pytest.mark.asyncio
async def test_resumed_run_waiting_for_user_announces_models_and_question(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, task = _task(db_session, status=TaskStatus.PAUSED)
    task_id = int(task.id)
    owner_id = int(owner.id)

    async def resume(*args: Any, **kwargs: Any) -> dict[str, Any]:
        _ask(task_id, owner_id)
        return {
            "status": "waiting_for_user",
            "success": False,
            "output": "Connect Gmail to continue",
            "metadata": {"pattern": "react"},
        }

    agent = MagicMock()
    agent.resume_execution_by_id = AsyncMock(side_effect=resume)
    sink = AsyncMock()
    monkeypatch.setattr(task_events, "_task_event_sink", sink)

    current = asyncio.current_task()
    assert current is not None
    background_task_manager.resume_tasks[task_id] = current
    try:
        await execute_resume_background(
            task_id=task_id,
            agent_service=agent,
            task_owner_user_id=owner_id,
        )
    finally:
        background_task_manager.resume_tasks.pop(task_id, None)

    db_session.expire_all()
    settled = db_session.get(Task, task_id)
    assert settled is not None
    assert settled.status == TaskStatus.WAITING_FOR_USER

    frames = _task_info_frames(sink)
    assert len(frames) == 1
    frame = frames[0]
    assert frame["status"] == TaskStatus.WAITING_FOR_USER.value
    assert frame["state_version"] == settled.state_version
    assert frame["model_name"] == "test-model"
    assert frame["compact_model_name"] == "test-compact-model"
    assert frame["waiting_interactions"] == INTERACTIONS
    assert frame["waiting_question"].startswith("Connect Gmail to continue")


class _NoopAgentService:
    def set_conversation_history(
        self, history, *, watermark=None, event_watermark=None
    ):
        pass

    def set_execution_context_messages(self, messages):
        pass

    def set_recovered_skill_context(self, skill_context):
        pass


class _NoopBackgroundTaskManager:
    running_tasks: dict = {}

    async def wait_for_previous(self, task_id):
        pass

    def cleanup_task(self, task_id):
        pass


@pytest.mark.asyncio
async def test_run_waiting_for_user_announces_models_and_question(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    lease = TaskLease(
        attempt_id="test-attempt",
        task_id=0,
        runner_id="test-runner",
        run_id="run-1",
    )
    owner, task = _task(db_session, status=TaskStatus.RUNNING, lease=lease)
    task_id = int(task.id)
    owner_id = int(owner.id)
    lease = TaskLease(
        attempt_id=lease.attempt_id,
        task_id=task_id,
        runner_id=lease.runner_id,
        run_id=lease.run_id,
    )

    class AgentManager:
        async def get_agent_for_task(self, task_id, db, **kwargs):
            return _NoopAgentService()

        async def execute_task(self, **kwargs):
            _ask(task_id, owner_id)
            return {
                "status": "waiting_for_user",
                "success": False,
                "output": "Connect Gmail to continue",
                "file_outputs": [],
            }

    sink = AsyncMock()
    monkeypatch.setattr(task_events, "_task_event_sink", sink)
    monkeypatch.setattr(
        task_execution_service, "background_task_manager", _NoopBackgroundTaskManager()
    )

    await execute_task_background(
        task_id=task_id,
        user_message="send the report",
        context={},
        agent_manager=AgentManager(),
        task_owner_user_id=owner_id,
        llm_user_message="send the report",
        task_setup_snapshot=TaskSetupSnapshot(
            task=_TaskFields(
                id=task_id,
                user_id=owner_id,
                status=TaskStatus.RUNNING,
                source=None,
                agent_id=None,
                agent_config=None,
                model_name="test-model",
                compact_model_name="test-compact-model",
                execution_mode="balanced",
                agent_type="standard",
                run_id=lease.run_id,
            ),
            runtime_user=RuntimeUserFields(id=owner_id, is_admin=False),
            has_reconstructable_history=False,
            task_pattern="single_call",
            task_llm=None,
            task_fast_llm=None,
            task_vision_llm=None,
            task_compact_llm=None,
            agent=None,
            agent_config=None,
            excluded_agent_id=None,
        ),
        expected_run_id=lease.run_id,
        task_lease=lease,
        resolved_execution_scope=None,
    )

    db_session.expire_all()
    settled = db_session.get(Task, task_id)
    assert settled is not None
    assert settled.status == TaskStatus.WAITING_FOR_USER

    waiting_frames = [
        frame
        for frame in _task_info_frames(sink)
        if frame["status"] == TaskStatus.WAITING_FOR_USER.value
    ]
    assert len(waiting_frames) == 1
    frame = waiting_frames[0]
    assert frame["state_version"] == settled.state_version
    assert frame["model_name"] == "test-model"
    assert frame["compact_model_name"] == "test-compact-model"
    assert frame["waiting_interactions"] == INTERACTIONS
    assert frame["waiting_question"].startswith("Connect Gmail to continue")


def test_waiting_fields_only_while_the_task_waits_at_the_pause_version(
    db_session,
) -> None:
    owner, task = _task(db_session, status=TaskStatus.WAITING_FOR_USER)
    task_id = int(task.id)
    _ask(task_id, int(owner.id))
    state_version = int(task.state_version or 0)

    at_pause = _pause_task_info_fields_sync(task_id, {"state_version": state_version})
    assert at_pause["model_name"] == "test-model"
    assert at_pause["waiting_interactions"] == INTERACTIONS

    # The task moved on after this pause: its own later frames say what it
    # waits for, so this one carries the models only.
    moved_on = _pause_task_info_fields_sync(
        task_id, {"state_version": state_version + 1}
    )
    assert moved_on["model_name"] == "test-model"
    assert "waiting_question" not in moved_on
    assert "waiting_interactions" not in moved_on


def test_a_paused_task_gets_no_waiting_fields(db_session) -> None:
    owner, task = _task(db_session, status=TaskStatus.PAUSED)
    _ask(int(task.id), int(owner.id))

    fields = _pause_task_info_fields_sync(int(task.id), {})

    assert fields["model_name"] == "test-model"
    assert "waiting_interactions" not in fields


def test_a_failed_read_leaves_the_fields_out(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, task = _task(db_session, status=TaskStatus.WAITING_FOR_USER)

    def broken_session_local() -> Any:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(
        task_execution_service, "get_session_local", broken_session_local
    )

    assert _pause_task_info_fields_sync(int(task.id), {}) == {}
