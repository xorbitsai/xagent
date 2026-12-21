"""``agents.tool_choice`` reaches the model-calling loop on every run path."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xagent.core.agent.execution_adapter import (
    AgentExecutionAdapter,
    AgentExecutionConfig,
)
from xagent.core.agent.service import AgentService
from xagent.web.models.task import Task, TaskStatus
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


def _agent_row(tool_choice: Any) -> Any:
    return SimpleNamespace(
        id=7, models=None, execution_mode="balanced", instructions=None, skills=[],
        knowledge_bases=[], tool_categories=None, tool_choice=tool_choice,
        reasoning_effort=None,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("stored", "expected"),
    [("auto", "auto"), (None, None), ("bogus", None)],
)
def test_builder_config_carries_the_stored_value(stored, expected) -> None:
    config = load_agent_builder_config(_agent_row(stored), MagicMock(), 1)

    assert config["tool_choice"] == expected


@pytest.mark.parametrize(
    ("sent", "expected"),
    [("auto", "auto"), ("default", None), ("bogus", None)],
)
def test_inline_preview_config_normalizes_the_sent_value(sent, expected) -> None:
    task = SimpleNamespace(
        execution_mode="balanced",
        agent_config={"instructions": "x", "tool_choice": sent},
    )

    config = load_task_inline_agent_config(task)

    assert config is not None
    assert config["tool_choice"] == expected


def _task() -> Task:
    return Task(
        id=1,
        user_id=7,
        title="t",
        description="d",
        status=TaskStatus.PENDING,
        agent_type="standard",
    )


@pytest.fixture
def agent_manager() -> AgentServiceManager:
    return AgentServiceManager()


@pytest.fixture
def owner() -> User:
    return User(id=7, username="owner", password_hash="x", is_admin=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_choice", ["auto", None])
async def test_new_run_path_passes_the_setting_to_the_service(
    agent_manager, owner, tool_choice, tmp_path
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
            "tool_choice": tool_choice,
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

    assert service_class.call_args.kwargs["agent_tool_choice"] == tool_choice


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_choice", ["auto"])
async def test_rebuilt_from_history_path_passes_the_setting(
    agent_manager, owner, tool_choice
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
            "tool_choice": tool_choice,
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

    assert service_class.call_args.kwargs["agent_tool_choice"] == tool_choice


@pytest.mark.parametrize(
    ("pattern", "reach"),
    [
        ("react", lambda p: [p.agent_tool_choice]),
        ("single_call", lambda p: [p.agent_tool_choice]),
        ("dag_plan_execute", lambda p: [p.react_agent_tool_choice]),
        (
            "auto",
            lambda p: [
                p.react_pattern.agent_tool_choice,
                p.dag_pattern.react_agent_tool_choice,
            ],
        ),
    ],
)
def test_adapter_hands_the_setting_to_every_pattern_it_builds(pattern, reach) -> None:
    config = AgentExecutionConfig(
        name="a", pattern=pattern, llm=None, agent_tool_choice="auto"
    )

    built, _kind = AgentExecutionAdapter(config)._build_pattern()

    assert reach(built) == ["auto"] * len(reach(built))


@pytest.mark.asyncio
async def test_service_applies_the_setting_to_a_reused_adapter() -> None:
    """The service keeps one adapter across turns; a changed setting is
    synchronized into it before the next turn runs."""

    class _LLM:
        supports_forced_tool_choice = True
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
    )

    await service.execute_task("first")
    service.agent_tool_choice = None
    await service.execute_task("second")

    assert [call["tool_choice"] for call in llm.calls] == ["auto", "required"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent", "expected"), [("auto", "auto"), ("default", None), (None, None)]
)
async def test_rest_preview_passes_the_setting_to_the_service(sent, expected) -> None:
    from xagent.web.api.agents import AgentPreviewRequest, preview_agent

    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = MagicMock()
    user = User()
    user.id, user.is_admin, user.preferences = 7, False, None
    request = AgentPreviewRequest(
        models={"general": 1}, tool_categories=["basic"], message="hi"
    )
    if sent is not None:
        request.tool_choice = sent
    with (
        patch("xagent.web.api.agents.UserAwareModelStorage"),
        patch("xagent.web.api.agents.InMemoryMemoryStore"),
        patch("xagent.web.api.agents.AgentService") as service_cls,
    ):
        service_cls.return_value.execute_task = AsyncMock(
            return_value={"output": "ok", "status": "completed"}
        )
        await preview_agent(request=request, current_user=user, db=db)

    assert service_cls.call_args.kwargs["agent_tool_choice"] == expected
