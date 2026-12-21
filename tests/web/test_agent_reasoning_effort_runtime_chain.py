"""``agents.reasoning_effort`` reaches the model-calling loop on every run
path."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from xagent.core.agent.execution_adapter import (
    AgentExecutionAdapter,
    AgentExecutionConfig,
)
from xagent.core.agent.service import AgentService
from xagent.web.models.user import User
from xagent.web.services.agent_service_manager import AgentServiceManager
from xagent.web.services.llm_utils import (
    load_agent_builder_config,
    load_task_inline_agent_config,
)

from .test_agent_manager_reconstruction import (  # noqa: F401
    _build_reconstruction_snapshot,
    legacy_task_selection,
)
from .test_agent_tool_choice_runtime_chain import _agent_row, _task


@pytest.mark.parametrize(
    ("stored", "expected"), [("low", "low"), (None, None), ("bogus", None)]
)
def test_builder_config_carries_the_stored_value(stored, expected) -> None:
    row = _agent_row("auto")
    row.reasoning_effort = stored

    config = load_agent_builder_config(row, MagicMock(), 1)

    assert config["reasoning_effort"] == expected


@pytest.mark.parametrize(
    ("sent", "tool_choice", "expected"),
    [
        ("low", "auto", "low"),
        ("off", None, "off"),
        ("default", "auto", None),
        ("bogus", "auto", None),
        ("high", "required", None),
    ],
)
def test_inline_preview_config_drops_a_bad_or_conflicting_value(
    sent, tool_choice, expected
) -> None:
    task = SimpleNamespace(
        execution_mode="balanced",
        agent_config={
            "instructions": "x",
            "tool_choice": tool_choice,
            "reasoning_effort": sent,
        },
    )

    config = load_task_inline_agent_config(task)

    assert config is not None
    assert config["reasoning_effort"] == expected


@pytest.fixture
def agent_manager() -> AgentServiceManager:
    return AgentServiceManager()


@pytest.fixture
def owner() -> User:
    return User(id=7, username="owner", password_hash="x", is_admin=False)


@pytest.mark.asyncio
async def test_new_run_path_passes_the_setting_to_the_service(
    agent_manager, owner, tmp_path
) -> None:
    task = _task()
    snapshot = _build_reconstruction_snapshot(
        task,
        owner,
        task_llm=MagicMock(),
        agent_config={
            "instructions": "Base.",
            "knowledge_bases": [],
            "skills": [],
            "tool_choice": "auto",
            "reasoning_effort": "low",
        },
    )
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = task

    with (
        patch(
            "xagent.web.services.agent_service_manager.AgentService"
        ) as service_class,
        patch(
            "xagent.web.services.llm_utils.UserAwareModelStorage.resolve_llms_from_names",
            return_value=(MagicMock(), None, None, None),
        ),
        patch(
            "xagent.web.services.agent_service_manager.get_memory_store",
            return_value=MagicMock(),
        ),
        patch(
            "xagent.web.services.workspace_binding.get_uploads_dir",
            return_value=tmp_path / "uploads",
        ),
        patch("xagent.core.tools.adapters.vibe.factory.ToolFactory") as factory,
    ):
        factory.create_all_tools = AsyncMock(return_value=[])
        factory.create_workspace_async = AsyncMock(return_value=MagicMock())
        service_class.return_value = MagicMock()
        await agent_manager.get_agent_for_task(
            1,
            db,
            user=owner,
            task_setup_snapshot=snapshot,
            task_owner_user_id=7,
            resolved_execution_scope=None,
        )

    assert service_class.call_args.kwargs["agent_reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_rebuilt_from_history_path_passes_the_setting(
    agent_manager, owner
) -> None:
    from datetime import datetime

    from xagent.web.models.task import TraceEvent

    task = _task()
    events = [
        TraceEvent(
            id=1,
            task_id=1,
            event_id="event1",
            event_type="task_start_general",
            timestamp=datetime.now(),
            step_id=None,
            parent_event_id=None,
            data={"goal": "g"},
        )
    ]
    snapshot = _build_reconstruction_snapshot(
        task,
        owner,
        trace_events=events,
        task_llm=MagicMock(),
        task_pattern="react",
        agent_config={
            "instructions": "",
            "skills": [],
            "knowledge_bases": [],
            "tool_choice": "auto",
            "reasoning_effort": "low",
        },
    )
    tool_config = MagicMock()
    tool_config.get_task_runtime_workspace.return_value = None

    with (
        patch(
            "xagent.web.services.agent_service_manager.create_default_tools",
            new=AsyncMock(return_value=(["tool"], tool_config)),
        ),
        patch("xagent.web.sandbox_manager.get_sandbox_manager", return_value=None),
        patch(
            "xagent.web.services.agent_service_manager.AgentService"
        ) as service_class,
    ):
        instance = MagicMock()
        instance.reconstruct_from_history = AsyncMock()
        service_class.return_value = instance
        await agent_manager._reconstruct_agent_from_history(
            1, None, task_setup_snapshot=snapshot
        )

    assert service_class.call_args.kwargs["agent_reasoning_effort"] == "low"


@pytest.mark.parametrize(
    ("pattern", "reach"),
    [
        ("react", lambda p: [p.agent_reasoning_effort]),
        ("single_call", lambda p: [p.agent_reasoning_effort]),
        ("dag_plan_execute", lambda p: [p.react_agent_reasoning_effort]),
        (
            "auto",
            lambda p: [
                p.react_pattern.agent_reasoning_effort,
                p.dag_pattern.react_agent_reasoning_effort,
            ],
        ),
    ],
)
def test_adapter_hands_the_setting_to_every_pattern_it_builds(pattern, reach) -> None:
    config = AgentExecutionConfig(
        name="a", pattern=pattern, llm=None, agent_reasoning_effort="low"
    )

    built, _kind = AgentExecutionAdapter(config)._build_pattern()

    assert reach(built) == ["low"] * len(reach(built))


@pytest.mark.asyncio
async def test_service_applies_the_setting_to_a_reused_adapter() -> None:
    """The service keeps one adapter across turns; a changed setting is
    synchronized into it before the next turn runs."""

    class _LLM:
        supports_forced_tool_choice = True
        supports_reasoning_effort = True
        model_name = "scripted"

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def chat(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            args = {"response_language": "English", "answer": "ok"}
            args["outcome"] = "completed"
            return {"tool_calls": [{"id": "f", "name": "final_answer", "args": args}]}

    llm = _LLM()
    service = AgentService(
        name="svc",
        id="svc-sync",
        pattern="react",
        llm=llm,
        tools=[],
        enable_default_tools=False,
        enable_workspace=False,
        memory_enabled=False,
        skills_enabled=False,
        user_interaction_enabled=False,
        agent_tool_choice="auto",
        agent_reasoning_effort="low",
    )

    await service.execute_task("first")
    service.agent_reasoning_effort = None
    await service.execute_task("second")

    assert [call.get("agent_reasoning_effort") for call in llm.calls] == ["low", None]


def _preview_request(**fields: Any) -> Any:
    from xagent.web.api.agents import AgentPreviewRequest

    return AgentPreviewRequest(
        models={"general": 1}, tool_categories=["basic"], message="hi", **fields
    )


def _preview_user() -> User:
    user = User()
    user.id, user.is_admin, user.preferences = 7, False, None
    return user


@pytest.mark.asyncio
async def test_rest_preview_passes_the_setting_to_the_service() -> None:
    from xagent.web.api.agents import preview_agent

    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = MagicMock()
    with (
        patch("xagent.web.api.agents.UserAwareModelStorage"),
        patch("xagent.web.api.agents.InMemoryMemoryStore"),
        patch("xagent.web.api.agents.AgentService") as service_cls,
    ):
        service_cls.return_value.execute_task = AsyncMock(
            return_value={"output": "ok", "status": "completed"}
        )
        await preview_agent(
            request=_preview_request(tool_choice="auto", reasoning_effort="low"),
            current_user=_preview_user(),
            db=db,
        )

    assert service_cls.call_args.kwargs["agent_reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_rest_preview_refuses_a_conflicting_pair_before_any_work() -> None:
    from xagent.web.api.agents import preview_agent

    db = MagicMock()
    with patch("xagent.web.api.agents.AgentService") as service_cls:
        with pytest.raises(HTTPException) as caught:
            await preview_agent(
                request=_preview_request(
                    tool_choice="required", reasoning_effort="high"
                ),
                current_user=_preview_user(),
                db=db,
            )

    assert caught.value.status_code == 422
    assert caught.value.detail == "reasoning_effort 'high' requires tool_choice 'auto'"
    service_cls.assert_not_called()
    db.query.assert_not_called()
