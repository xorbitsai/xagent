"""An open conversation picks up a save or rollback of its agent.

The task snapshot carries the agent's current version number
(``AgentRuntimeFields.version_no``); ``AgentServiceManager`` rebuilds a
cached service built from another number, except while its run is in
progress or waiting, and the snapshot reads the number before the row.
"""

from __future__ import annotations

import ast
import inspect
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from tests.web.services.test_task_model_override import _Builds, _snapshot
from xagent.web.models.task import TaskStatus
from xagent.web.services import agent_service_manager, llm_utils
from xagent.web.services.task_setup_snapshot import TaskSetupSnapshot


def _at(version_no: int) -> TaskSetupSnapshot:
    base = _snapshot(["basic"])
    assert base.agent is not None
    return replace(base, agent=replace(base.agent, version_no=version_no))


async def test_a_new_agent_version_rebuilds_the_cached_service() -> None:
    builds = _Builds()
    one = await builds.get(_at(2))
    same = await builds.get(_at(2))
    two = await builds.get(_at(3))

    assert same is one
    assert two is not one
    assert len(builds.services) == 2
    assert builds.manager._cached_agent_version(42) == 3


@pytest.mark.parametrize(
    "status",
    [
        {"is_running": True, "is_resumable": False},
        {"is_running": False, "is_resumable": True},
    ],
    ids=["running", "waiting"],
)
async def test_the_rebuild_waits_for_the_run_in_progress(
    status: dict[str, bool],
) -> None:
    builds = _Builds()
    service = await builds.get(_at(2))
    service.execution_status = status

    during = await builds.get(_at(3))
    # Still known as built from version 2, so the next turn rebuilds.
    assert builds.manager._cached_agent_version(42) == 2
    service.execution_status = {"is_running": False, "is_resumable": False}
    after = await builds.get(_at(3))

    assert during is service
    assert after is not service
    assert len(builds.services) == 2


async def test_an_unreadable_run_status_defers_the_rebuild() -> None:
    """``get_execution_status`` raising counts as a run in progress."""
    builds = _Builds()
    service = await builds.get(_at(2))
    with patch.object(
        service, "get_execution_status", side_effect=RuntimeError("unavailable")
    ):
        during = await builds.get(_at(3))
        assert builds.manager._cached_agent_version(42) == 2
    after = await builds.get(_at(3))

    assert during is service
    assert after is not service
    assert len(builds.services) == 2


async def test_a_lookup_without_a_snapshot_or_agent_does_not_compare() -> None:
    builds = _Builds()
    service = await builds.get(_at(2))

    assert await builds.get(None) is service
    assert await builds.get(replace(_at(5), agent=None)) is service
    assert len(builds.services) == 1


async def test_a_service_rebuilt_from_history_records_its_version() -> None:
    """A later turn of a conversation with history is rebuilt from it."""
    builds = _Builds()
    reconstructed: list[Any] = []

    async def reconstruct(task_id: int, db: Any, **_kwargs: Any) -> None:
        service = MagicMock()
        service.get_execution_status = lambda _id: {
            "is_running": False,
            "is_resumable": False,
        }
        builds.manager._agents[task_id] = service
        reconstructed.append(service)

    def running(version_no: int) -> TaskSetupSnapshot:
        base = _at(version_no)
        return replace(
            base,
            task=replace(base.task, status=TaskStatus.RUNNING),
            has_reconstructable_history=True,
        )

    with patch.object(
        builds.manager, "_reconstruct_agent_from_history", new=reconstruct
    ):
        one = await builds.get(running(2))
        assert builds.manager._cached_agent_version(42) == 2
        same = await builds.get(running(2))

    assert same is one
    assert reconstructed == [one]


async def test_a_service_cached_by_another_path_is_rebuilt_on_its_next_lookup() -> None:
    builds = _Builds()
    await builds.get(_at(2))
    replacement = MagicMock()
    replacement.get_execution_status.return_value = {
        "is_running": False,
        "is_resumable": False,
    }
    builds.manager._agents[42] = replacement

    assert builds.manager._cached_agent_version(42) is None
    rebuilt = await builds.get(_at(2))

    assert rebuilt is not replacement
    assert len(builds.services) == 2
    assert builds.manager._cached_agent_version(42) == 2


async def test_removing_the_runtime_forgets_its_version() -> None:
    builds = _Builds()
    await builds.get(_at(2))

    builds.manager.remove_agent(42)

    assert 42 not in builds.manager._agent_built_versions


def test_the_version_is_read_before_the_agent_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    agent_row = SimpleNamespace(
        id=7,
        name="Assistant",
        status="draft",
        instructions="x",
        team_id=None,
        user_id=1,
    )

    def version(_session: Any, agent_id: int) -> int:
        order.append("version")
        assert agent_id == 7
        return 4

    def load_row(*_args: Any) -> Any:
        order.append("row")
        return agent_row

    monkeypatch.setattr(
        "xagent.web.services.agent_versions.current_version_no", version
    )
    monkeypatch.setattr(llm_utils, "_load_agent_for_task_runtime", load_row)
    monkeypatch.setattr(
        llm_utils,
        "load_agent_builder_config",
        lambda *_args: {"llms": [None, None, None, None], "execution_mode": "balanced"},
    )
    monkeypatch.setattr(
        llm_utils.UserAwareModelStorage,
        "resolve_llms_from_names",
        lambda self, ids, user_id: (None, None, None, None),
    )
    task_row = SimpleNamespace(
        id=42,
        user_id=1,
        agent_id=7,
        execution_mode="balanced",
        model_id=None,
        model_name=None,
        small_fast_model_id=None,
        small_fast_model_name=None,
        visual_model_id=None,
        visual_model_name=None,
        compact_model_id=None,
        compact_model_name=None,
    )
    with patch(
        "xagent.web.services.workforce_runtime.resolve_workforce_task_runtime",
        return_value=None,
    ):
        config = llm_utils.resolve_task_runtime_config_core(
            task_row, MagicMock(), user_id=1
        )

    assert order == ["version", "row"]
    assert config.agent_fields is not None
    assert config.agent_fields.version_no == 4


def _popped_maps(statements: list[ast.stmt]) -> set[str]:
    """``self.<map>`` names popped or deleted from directly in ``statements``."""
    names: set[str] = set()
    for statement in statements:
        owner: ast.expr | None = None
        if (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and isinstance(statement.value.func, ast.Attribute)
            and statement.value.func.attr == "pop"
        ):
            owner = statement.value.func.value
        elif isinstance(statement, ast.Delete) and isinstance(
            statement.targets[0], ast.Subscript
        ):
            owner = statement.targets[0].value
        if (
            isinstance(owner, ast.Attribute)
            and isinstance(owner.value, ast.Name)
            and owner.value.id == "self"
        ):
            names.add(owner.attr)
    return names


def test_every_eviction_forgets_the_built_version() -> None:
    """A block that drops a cached service with its model override drops its
    built version too, so the map keeps no evicted service alive."""
    tree = ast.parse(inspect.getsource(agent_service_manager))
    evictions: list[tuple[int, bool]] = []
    for node in ast.walk(tree):
        for name in ("body", "orelse", "finalbody"):
            statements = getattr(node, name, None)
            if not isinstance(statements, list) or not statements:
                continue
            if not isinstance(statements[0], ast.stmt):
                continue
            popped = _popped_maps(statements)
            if {"_agents", "_agent_model_overrides"} <= popped:
                evictions.append(
                    (statements[0].lineno, "_agent_built_versions" in popped)
                )

    # At least the eight evictions, the version rebuild and ``remove_agent``;
    # fewer means the scan stopped finding them.
    assert len(evictions) >= 10
    assert [line for line, forgets in evictions if not forgets] == []
