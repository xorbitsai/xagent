"""A warm resume must reread durable skill loads from committed history."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.web.services.test_resume_outbound_handler import (
    _task,
    _user,
)
from tests.web.services.test_resume_outbound_handler import (
    db_session as db_session_fixture,
)
from xagent.core.agent import ExecutionContext
from xagent.core.agent.context.execution import (
    COMPACT_LOADED_SKILLS_METADATA_KEY,
    MODEL_CONTEXT_WATERMARK_METADATA_KEY,
)
from xagent.core.agent.context.skill_tool import (
    DURABLE_LOADED_SKILLS_INCOMPLETE_METADATA_KEY,
)
from xagent.web.models.task import TaskStatus, TraceEvent
from xagent.web.models.task_execution_event import TaskExecutionEvent
from xagent.web.services import task_execution as task_execution_service
from xagent.web.services.task_execution import (
    background_task_manager,
    execute_resume_background,
)
from xagent.web.services.task_execution_context_service import (
    load_task_loaded_skill_names,
)

db_session = db_session_fixture


@pytest.mark.asyncio
async def test_warm_resume_refreshes_durable_skills_from_history(
    db_session: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _user(db_session, "owner")
    task = _task(db_session, owner.id, status=TaskStatus.PAUSED)
    task_id = int(task.id)
    db_session.add(
        TraceEvent(
            task_id=task_id,
            build_id=None,
            event_id="load-alpha",
            event_type="tool_execution_end",
            timestamp=datetime.now(timezone.utc),
            step_id=None,
            parent_event_id=None,
            data={
                "tool_name": "load_skill",
                "tool_call_id": "call-alpha",
                "success": True,
                "result": {"success": True, "skill_name": "alpha"},
            },
        )
    )
    db_session.commit()

    agent = MagicMock()
    agent._recovered_durable_loaded_skill_names = []

    def _set_names(names: list[str]) -> None:
        agent._recovered_durable_loaded_skill_names = list(names)

    agent.set_recovered_durable_loaded_skill_names = MagicMock(side_effect=_set_names)
    seen: dict[str, Any] = {}

    async def _resume(_task_id_str: str, **_kwargs: Any) -> dict[str, Any]:
        seen["names_at_resume"] = list(agent._recovered_durable_loaded_skill_names)
        return {
            "status": "waiting_for_user",
            "success": True,
            "output": "",
            "agent_result": {"context": SimpleNamespace(messages=[])},
        }

    agent.resume_execution_by_id = AsyncMock(side_effect=_resume)
    monkeypatch.setattr(
        task_execution_service,
        "_prepare_workspace_inputs_for_agent",
        lambda service: None,
    )

    background_task_manager.resume_tasks[task_id] = asyncio.current_task()
    try:
        await execute_resume_background(
            task_id=task_id,
            agent_service=agent,
            task_owner_user_id=int(owner.id),
        )
    finally:
        background_task_manager.resume_tasks.pop(task_id, None)

    agent.set_recovered_durable_loaded_skill_names.assert_called_once_with(["alpha"])
    assert seen["names_at_resume"] == ["alpha"]


@pytest.mark.asyncio
async def test_failed_warm_read_never_commits_an_incomplete_skill_baseline(
    db_session: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.core.agent.test_execution_adapter import (
        FakeLLM,
        NoSkillManager,
        TracerCheckpointStore,
    )
    from xagent.core.agent.execution_adapter import (
        AgentExecutionAdapter,
        AgentExecutionConfig,
    )

    owner = _user(db_session, "owner")
    task = _task(db_session, owner.id, status=TaskStatus.PAUSED)
    task.conversation_storage_version = 2
    task.conversation_event_sequence = 1
    task_id = int(task.id)
    db_session.add(
        TaskExecutionEvent(
            event_id="committed-alpha-load",
            task_id=task_id,
            sequence=1,
            scope_id="root",
            idempotency_key="committed-alpha-load",
            kind="tool_execution_end",
            payload_version=1,
            payload={
                "data": {
                    "tool_name": "load_skill",
                    "tool_call_id": "call-alpha",
                    "success": True,
                    "result": {"success": True, "skill_name": "alpha"},
                }
            },
            occurred_at=datetime.now(timezone.utc),
        )
    )
    db_session.commit()

    tracer = TracerCheckpointStore()
    stored = ExecutionContext(execution_id=str(task_id))
    stored.compact_config.threshold = 1
    stored.metadata[MODEL_CONTEXT_WATERMARK_METADATA_KEY] = {
        "scope_id": "root",
        "event_id": "committed-alpha-load",
        "sequence": 1,
    }
    for index in range(3):
        stored.add_user_message(f"earlier message {index}")
    await tracer.checkpoint(
        execution_id=str(task_id),
        context=stored.to_dict(),
        status="interrupted",
        pattern="ReActPattern",
        pattern_state={},
    )

    agent = MagicMock()
    agent._durable_incomplete = False
    agent.set_recovered_durable_loaded_skill_names = MagicMock(
        side_effect=lambda _names: setattr(agent, "_durable_incomplete", False)
    )
    agent.set_recovered_durable_loaded_skills_incomplete = MagicMock(
        side_effect=lambda: setattr(agent, "_durable_incomplete", True)
    )
    compact_data: dict[str, Any] = {}

    async def _resume(_task_id_str: str, **_kwargs: Any) -> dict[str, Any]:
        assert agent._durable_incomplete is True
        llm = FakeLLM([{"content": "summary"}, {"content": "done"}])
        llm.context_window = 32_000
        adapter = AgentExecutionAdapter(
            AgentExecutionConfig(
                name="failed-warm-resume",
                pattern="react",
                llm=llm,
                tools=[],
                tracer=tracer,
                service_id="failed-warm-resume-service",
                skill_manager=NoSkillManager(),
                recovered_durable_loaded_skill_names=["stale"],
                recovered_durable_loaded_skills_incomplete=(agent._durable_incomplete),
            )
        )
        resumed = await adapter.resume(str(task_id), task="continue")
        compact_end = next(
            event
            for event in tracer.events
            if event["event_type"] == "action_end_compact"
        )
        compact_data.update(compact_end["data"])
        context = resumed["agent_result"]["context"]
        assert context.metadata.get(DURABLE_LOADED_SKILLS_INCOMPLETE_METADATA_KEY)
        return {
            "status": "waiting_for_user",
            "success": True,
            "output": "",
            "agent_result": {"context": context},
        }

    agent.resume_execution_by_id = AsyncMock(side_effect=_resume)
    monkeypatch.setattr(
        task_execution_service,
        "_load_resumed_durable_skill_names_sync",
        MagicMock(side_effect=RuntimeError("database unavailable")),
    )
    monkeypatch.setattr(
        task_execution_service,
        "_prepare_workspace_inputs_for_agent",
        lambda service: None,
    )

    background_task_manager.resume_tasks[task_id] = asyncio.current_task()
    try:
        await execute_resume_background(
            task_id=task_id,
            agent_service=agent,
            task_owner_user_id=int(owner.id),
        )
    finally:
        background_task_manager.resume_tasks.pop(task_id, None)

    agent.set_recovered_durable_loaded_skills_incomplete.assert_called_once_with()
    # The partial cached set never becomes the committed baseline.
    assert COMPACT_LOADED_SKILLS_METADATA_KEY not in compact_data

    db_session.add(
        TaskExecutionEvent(
            event_id="native-summary",
            task_id=task_id,
            sequence=50,
            scope_id="root",
            idempotency_key="native-summary",
            kind="action_end_compact",
            payload_version=1,
            payload={"data": compact_data},
            occurred_at=datetime.now(timezone.utc),
        )
    )
    task.conversation_event_sequence = 50
    db_session.commit()

    # The database recovered: the omitted baseline keeps the load recoverable.
    assert load_task_loaded_skill_names(db_session, task_id) == ["alpha"]
