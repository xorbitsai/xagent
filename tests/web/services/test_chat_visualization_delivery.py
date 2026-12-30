"""Web Chat and Widget opt in to ``show_visualization`` end to end."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from tests.core.agent.test_visualization_react import (
    WEEKLY,
    _call,
    _ScriptedLLM,
    _visualization_args,
)
from tests.web.api.test_chat_team_scope_wiring_behavioral import _make_snapshot
from tests.web.api.test_chat_visualization_wiring import _with_workforce
from tests.web.services.test_task_execution_event_store import engine as engine_fixture
from tests.web.services.test_task_execution_event_store import (
    task_id as task_id_fixture,
)
from tests.web.services.test_task_execution_event_writer import (
    canonical as canonical_fixture,
)
from tests.web.services.test_task_execution_event_writer import (
    facts,
)
from xagent.core.agent import ExecutionContext, PatternRuntime, ReActPattern
from xagent.core.agent.visualization import VISUALIZATION_TOOL_NAME
from xagent.core.tools.adapters.vibe.factory import ToolFactory
from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec
from xagent.web.models.chat_message import TaskChatMessage
from xagent.web.services import task_execution
from xagent.web.services.agent_service_manager import AgentServiceManager
from xagent.web.services.task_event_display import convert_display_event
from xagent.web.services.task_execution import make_agent_outbound_handler
from xagent.web.services.task_setup_snapshot import TaskSetupSnapshot
from xagent.web.tools import config as web_tool_config

canonical = canonical_fixture
engine = engine_fixture
task_id = task_id_fixture


def _chat_snapshot(task_id: int, source: str) -> TaskSetupSnapshot:
    base = _make_snapshot()
    return dataclasses.replace(
        base,
        task=dataclasses.replace(
            base.task,
            id=task_id,
            source=source,
            channel_id=None,
            channel_name="Web Widget" if source == "widget" else None,
            telegram_user_id=None,
            sdk_credential_kind=None,
        ),
        agent_config={
            **base.agent_config,
            "execution_mode": "balanced",
            "tool_categories": ["web_tools"],
        },
    )


@pytest.fixture
def isolated_chat_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XAGENT_STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("XAGENT_UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(web_tool_config, "resolve_tool_credential", lambda *_: None)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["internal", "widget"])
async def test_chat_and_widget_opt_in_and_deliver_visualization(
    canonical, isolated_chat_env, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    factory, tid = canonical
    snapshot = _chat_snapshot(tid, source)
    manager = AgentServiceManager()
    monkeypatch.setattr(
        manager, "_get_or_create_task_sandbox", AsyncMock(return_value=None)
    )
    tools, _ = await manager._build_tools_for_task(
        task_id=tid,
        task=snapshot.task,
        db=None,
        user=snapshot.runtime_user,
        agent_config=snapshot.agent_config,
        task_llm=None,
        task_vision_llm=None,
        task_setup_snapshot=snapshot,
    )
    assert VISUALIZATION_TOOL_NAME in {tool.name for tool in tools}

    publish = AsyncMock()
    monkeypatch.setattr(task_execution, "get_db", lambda: iter([factory()]))
    monkeypatch.setattr(task_execution, "publish_task_event", publish)
    call = _call(VISUALIZATION_TOOL_NAME, "viz-1", **_visualization_args())
    llm = _ScriptedLLM([{"tool_calls": [call]}, {"content": "Shown.", "done": True}])
    context = ExecutionContext()
    context.add_user_message("Show weekly shifts.")
    handler = make_agent_outbound_handler(tid, authoritative=True)
    runtime = PatternRuntime(execution_id=str(tid), outbound_message_handler=handler)
    result = await ReActPattern(max_iterations=8).run(
        context=context, tools=tools, llm=llm, runtime=runtime
    )

    assert result["success"] is True and result["response"] == "Shown."
    events = [item.args[0] for item in publish.await_args_list]
    [event] = [e for e in events if e["data"]["message_type"] == "visualization"]
    assert event["event_type"] == "agent_message"
    published_metadata = event["data"]["metadata"]
    visualization = published_metadata["visualization"]
    filled = [row[1] for row in visualization["rows"]]
    assert len(filled) == 7 and 0 in filled and sum(filled) == 38
    assert [column["key"] for column in visualization["columns"]] == ["date", "filled"]
    assert visualization["views"] == WEEKLY["views"]

    with factory() as db:
        (row,) = db.scalars(select(TaskChatMessage)).all()
        (fact,) = [item for item in facts(db, tid) if item.kind == "agent_message"]
    assert row.message_type == "visualization"
    assert row.message_metadata == published_metadata
    assert fact.payload["data"]["metadata"]["visualization"] == visualization
    replay = convert_display_event(fact, replay=True)
    assert replay is not None and replay["data"]["metadata"] == published_metadata


@pytest.mark.asyncio
async def test_visualization_requires_root_non_none_selection(
    isolated_chat_env, tmp_path: Path
) -> None:
    async def names(categories: list[str], parent_task_id: str | None) -> set[str]:
        config = web_tool_config.WebToolConfig(
            db=None,
            request=None,
            workspace_config={"base_dir": str(tmp_path), "task_id": "viz"},
            tool_selection_spec=ToolSelectionSpec.from_raw(tool_categories=categories),
            visualization_enabled=True,
            parent_task_id=parent_task_id,
        )
        return {tool.name for tool in await ToolFactory.create_all_tools(config)}

    assert VISUALIZATION_TOOL_NAME in await names(["web_tools"], None)
    assert VISUALIZATION_TOOL_NAME not in await names([], None)
    assert VISUALIZATION_TOOL_NAME not in await names(["web_tools"], "parent-task")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "preview"),
    [
        pytest.param("internal", False, id="internal"),
        pytest.param("widget", False, id="widget"),
        pytest.param("internal", True, id="preview"),
    ],
)
async def test_workforce_tasks_never_receive_visualization(
    canonical,
    isolated_chat_env,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    preview: bool,
) -> None:
    _, tid = canonical
    snapshot = _with_workforce(_chat_snapshot(tid, source), preview=preview)
    manager = AgentServiceManager()
    monkeypatch.setattr(
        manager, "_get_or_create_task_sandbox", AsyncMock(return_value=None)
    )
    tools, tool_config = await manager._build_tools_for_task(
        task_id=snapshot.task.id,
        task=snapshot.task,
        db=None,
        user=snapshot.runtime_user,
        agent_config=snapshot.agent_config,
        task_llm=None,
        task_vision_llm=None,
        task_setup_snapshot=snapshot,
    )
    assert VISUALIZATION_TOOL_NAME not in {tool.name for tool in tools}
    assert tool_config.get_parent_task_id() == str(snapshot.task.id)
