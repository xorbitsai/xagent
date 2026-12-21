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
from xagent.core.agent.context.skill_tool import (
    DURABLE_LOADED_SKILLS_METADATA_KEY,
    LOADED_SKILLS_METADATA_KEY,
)
from xagent.core.agent.runner import AgentRunner
from xagent.web.models.task import TaskStatus, TraceEvent
from xagent.web.services import task_execution as task_execution_service
from xagent.web.services.task_execution import (
    background_task_manager,
    execute_resume_background,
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

    # The paused turn's checkpoint-only load stays newer than history.
    context = ExecutionContext()
    context.metadata[LOADED_SKILLS_METADATA_KEY] = ["beta"]
    AgentRunner(agent=SimpleNamespace())._merge_restored_skill_metadata(
        context, {DURABLE_LOADED_SKILLS_METADATA_KEY: ["alpha"]}
    )
    assert context.metadata[DURABLE_LOADED_SKILLS_METADATA_KEY] == ["alpha", "beta"]
