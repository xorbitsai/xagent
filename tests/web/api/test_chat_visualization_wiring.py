"""Behavioral wiring pins for per-task visualization opt-in."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.web.api.test_chat_team_scope_wiring_behavioral import _make_snapshot
from xagent.web.services import agent_service_manager as asm
from xagent.web.services.agent_service_manager import (
    AgentServiceManager,
    _visualization_enabled_for_task,
)
from xagent.web.services.task_setup_snapshot import (
    TASK_FIELD_NOT_LOADED,
    TaskSetupSnapshot,
    _TaskFields,
)
from xagent.web.services.workforce_runtime import WorkforceTaskRuntime

_WIDGET = {"channel_id": 12, "channel_name": "Web Widget"}


def _task(source: str | None = "internal", **changes: Any) -> _TaskFields:
    defaults = {"channel_id": None, "channel_name": None, "telegram_user_id": None}
    return replace(_make_snapshot().task, source=source, **{**defaults, **changes})


def _snapshot(task: _TaskFields, *, opt_in: bool) -> TaskSetupSnapshot:
    base = _make_snapshot()
    return replace(
        base,
        task=task,
        agent_config={**(base.agent_config or {}), "visualization_enabled": opt_in},
    )


def _with_workforce(snapshot: TaskSetupSnapshot, *, preview: bool) -> TaskSetupSnapshot:
    workforce_id = None if preview else 17
    config = {
        "workforce_run_id": 101,
        "workforce_id": workforce_id,
        "workforce_snapshot": {
            "workforce": {"id": workforce_id},
            "manager": {"agent_id": 7},
            "workers": [{"agent_id": 11, "enabled": True}],
        },
    }
    runtime = WorkforceTaskRuntime(
        workforce_run_id=101,
        workforce_id=workforce_id or 0,
        snapshot=config["workforce_snapshot"],
        allowed_agent_ids=[11],
        agent_tool_overrides={},
        worker_tool_names={"agent_11"},
        manager_system_prompt=None,
        manager_agent_id=7,
    )
    return replace(
        snapshot,
        task=replace(snapshot.task, agent_config=config),
        agent_config={**(snapshot.agent_config or {}), **config},
        workforce_runtime=runtime,
    )


@pytest.mark.parametrize(
    "source", [None, "unknown", "sdk", "trigger", "shared_link", "a2a"]
)
def test_visualization_enabled_rejects_non_web_sources(source: str | None) -> None:
    assert _visualization_enabled_for_task(_task(source)) is False


@pytest.mark.parametrize(
    "changes",
    [
        {"channel_id": 12, "channel_name": "Deleted Telegram"},
        {"channel_name": "Deleted Telegram"},
        {"telegram_user_id": "telegram-user"},
        {"channel_id": TASK_FIELD_NOT_LOADED},
        {"channel_name": TASK_FIELD_NOT_LOADED},
        {"telegram_user_id": TASK_FIELD_NOT_LOADED},
    ],
)
def test_visualization_enabled_rejects_internal_metadata_or_unloaded_fields(
    changes: dict[str, Any],
) -> None:
    assert _visualization_enabled_for_task(_task("internal", **changes)) is False


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        pytest.param(None, False, id="missing-task"),
        pytest.param(
            SimpleNamespace(source="internal", agent_config=None, channel_name=None),
            False,
            id="legacy-missing-fields",
        ),
        pytest.param(_task(), True, id="internal-web-chat"),
        pytest.param(_task("widget", **_WIDGET), True, id="widget-with-channel"),
        pytest.param(
            _task("internal", agent_config={"is_preview": True}),
            False,
            id="preview-web-chat",
        ),
        pytest.param(
            _task("widget", **_WIDGET, agent_config={"is_preview": True}),
            False,
            id="preview-widget",
        ),
    ],
)
def test_visualization_enabled_for_task(task: Any, expected: bool) -> None:
    assert _visualization_enabled_for_task(task) is expected


@pytest.mark.parametrize("source", ["internal", "widget"])
def test_visualization_enabled_rejects_each_workforce_signal(source: str) -> None:
    task = _task(source, agent_config={"workforce_run_id": 101})
    assert _visualization_enabled_for_task(task) is False


async def _run_build(path: str, snapshot: TaskSetupSnapshot) -> tuple[bool, str | None]:
    manager = AgentServiceManager(request=SimpleNamespace(visualization_enabled=True))
    manager._default_llm = MagicMock()
    create_tools = AsyncMock(return_value=([], MagicMock()))
    policy = AsyncMock(return_value=MagicMock())
    with (
        patch.object(asm, "create_default_tools", new=create_tools),
        patch.object(
            manager, "_get_or_create_task_sandbox", AsyncMock(return_value=None)
        ),
        patch.object(manager, "_ensure_idle_sweep_task"),
        patch.object(manager, "_sweep_idle_runtimes"),
        patch.object(asm, "create_task_tracer", return_value=MagicMock()),
        patch.object(asm, "resolve_agent_service_memory_policy_async", new=policy),
        patch.object(asm, "AgentService", return_value=MagicMock()),
    ):
        if path == "reconstruct":
            await manager._build_tools_for_task(
                task_id=snapshot.task.id,
                task=snapshot.task,
                db=None,
                user=snapshot.runtime_user,
                agent_config=snapshot.agent_config,
                task_llm=None,
                task_vision_llm=None,
                task_setup_snapshot=snapshot,
            )
        else:
            await manager.get_agent_for_task(
                task_id=snapshot.task.id,
                db=None,
                user=snapshot.runtime_user,
                task_setup_snapshot=snapshot,
                resolved_execution_scope=None,
            )
    return (
        create_tools.await_args.kwargs["visualization_enabled"],
        create_tools.await_args.kwargs["parent_task_id"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["reconstruct", "snapshot-new"])
@pytest.mark.parametrize(
    ("task", "expected"),
    [
        pytest.param(_task(), True, id="internal-web-chat"),
        pytest.param(_task("widget", **_WIDGET), True, id="widget-with-channel"),
        pytest.param(_task("sdk"), False, id="sdk"),
        pytest.param(
            _task("internal", channel_name="Deleted Telegram"),
            False,
            id="stale-im",
        ),
        pytest.param(
            _task("widget", **_WIDGET, agent_config={"is_preview": True}),
            False,
            id="preview-widget",
        ),
    ],
)
async def test_build_path_forwards_visualization_enabled(
    path: str, task: _TaskFields, expected: bool
) -> None:
    visualization_enabled, parent_task_id = await _run_build(
        path, _snapshot(task, opt_in=not expected)
    )
    assert visualization_enabled is expected
    assert parent_task_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["reconstruct", "snapshot-new"])
@pytest.mark.parametrize(
    ("source", "preview"),
    [
        pytest.param("internal", False, id="internal"),
        pytest.param("widget", False, id="widget"),
        pytest.param("internal", True, id="preview"),
    ],
)
async def test_build_paths_suppress_visualization_for_workforce_tasks(
    path: str, source: str, preview: bool
) -> None:
    snapshot = _with_workforce(_snapshot(_task(source), opt_in=True), preview=preview)
    if preview:
        assert "is_preview" not in snapshot.task.agent_config

    visualization_enabled, parent_task_id = await _run_build(path, snapshot)
    assert visualization_enabled is False
    assert parent_task_id == str(snapshot.task.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["reconstruct", "snapshot-new"])
async def test_build_paths_reject_resolved_runtime_without_task_marker(
    path: str,
) -> None:
    base = _snapshot(_task("widget"), opt_in=True)
    snapshot = replace(
        base,
        workforce_runtime=_with_workforce(base, preview=False).workforce_runtime,
    )
    visualization_enabled, parent_task_id = await _run_build(path, snapshot)
    assert visualization_enabled is False
    assert parent_task_id == str(snapshot.task.id)
