"""``show_visualization``: host-opted-in intrinsic tool, never zero-tools."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from xagent.core.agent.visualization import (
    VISUALIZATION_TOOL_NAME as SHOW_VISUALIZATION_TOOL_NAME,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("categories", "enabled", "expected"),
    [
        # Admitted by the intrinsic rule: web_tools does not include it.
        (["web_tools"], True, True),
        # Disabled: the host opt-in is the only enablement path.
        (["web_tools"], False, False),
        # An explicit NONE selection excludes even an intrinsic tool.
        ([], True, False),
    ],
)
async def test_factory_offers_visualization_only_when_opted_in_and_selected(
    monkeypatch, tmp_path, categories: list[str], enabled: bool, expected: bool
) -> None:
    from xagent.core.tools.adapters.vibe.config import ToolConfig
    from xagent.core.tools.adapters.vibe.factory import ToolFactory
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    monkeypatch.setenv("SANDBOX_ENABLED", "false")
    config = ToolConfig(
        {"workspace": {"base_dir": str(tmp_path), "task_id": "visualization"}}
    )
    monkeypatch.setattr(config, "get_visualization_enabled", lambda: enabled)
    config._tool_selection_spec = ToolSelectionSpec.from_raw(tool_categories=categories)
    names = {tool.name for tool in await ToolFactory.create_all_tools(config)}
    assert (SHOW_VISUALIZATION_TOOL_NAME in names) is expected


@pytest.mark.asyncio
async def test_factory_visualization_is_off_by_default(monkeypatch, tmp_path) -> None:
    from xagent.core.tools.adapters.vibe.config import ToolConfig
    from xagent.core.tools.adapters.vibe.factory import ToolFactory
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    monkeypatch.setenv("SANDBOX_ENABLED", "false")
    config = ToolConfig(
        {
            "workspace": {"base_dir": str(tmp_path), "task_id": "visualization"},
            "visualization_enabled": True,
        }
    )
    assert config.get_visualization_enabled() is False
    config._tool_selection_spec = ToolSelectionSpec.from_raw(
        tool_categories=["web_tools"]
    )
    names = {tool.name for tool in await ToolFactory.create_all_tools(config)}
    assert SHOW_VISUALIZATION_TOOL_NAME not in names


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowlist", "expected"),
    [
        ([SHOW_VISUALIZATION_TOOL_NAME], True),
        (["calculator"], False),
    ],
)
async def test_factory_legacy_allowlist_still_filters_visualization(
    monkeypatch, tmp_path, allowlist: list[str], expected: bool
) -> None:
    from xagent.core.tools.adapters.vibe.config import ToolConfig
    from xagent.core.tools.adapters.vibe.factory import ToolFactory

    monkeypatch.setenv("SANDBOX_ENABLED", "false")
    config = ToolConfig(
        {
            "workspace": {"base_dir": str(tmp_path), "task_id": "visualization"},
            "allowed_tools": allowlist,
        }
    )
    monkeypatch.setattr(config, "get_visualization_enabled", lambda: True)
    names = {tool.name for tool in await ToolFactory.create_all_tools(config)}
    assert (SHOW_VISUALIZATION_TOOL_NAME in names) is expected


def test_visualization_tool_name_is_host_opted_in_intrinsic_not_zero_tools() -> None:
    from xagent.core.tools.adapters.vibe.base import (
        HOST_REGISTERED_INTRINSIC_TOOL_NAMES,
        INTRINSIC_TOOL_NAMES,
        ZERO_TOOLS_ADMITTED_TOOL_NAMES,
    )

    assert SHOW_VISUALIZATION_TOOL_NAME in HOST_REGISTERED_INTRINSIC_TOOL_NAMES
    assert SHOW_VISUALIZATION_TOOL_NAME in INTRINSIC_TOOL_NAMES
    assert SHOW_VISUALIZATION_TOOL_NAME not in ZERO_TOOLS_ADMITTED_TOOL_NAMES


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(SimpleNamespace(), id="missing-getter"),
        pytest.param(
            SimpleNamespace(get_visualization_enabled=True),
            id="noncallable-getter",
        ),
        pytest.param(
            SimpleNamespace(get_visualization_enabled=lambda: 1),
            id="truthy-non-bool",
        ),
    ],
)
async def test_create_visualization_tool_ignores_missing_or_non_bool_opt_in(
    config,
) -> None:
    from xagent.core.tools.adapters.vibe.visualization_tool import (
        create_visualization_tool,
    )

    assert await create_visualization_tool(config) == []


def test_visualization_opt_in_requires_explicit_true_on_a_root_task() -> None:
    from xagent.core.tools.adapters.vibe.config import ToolConfig
    from xagent.web.tools.config import WebToolConfig

    assert ToolConfig({}).get_visualization_enabled() is False
    assert WebToolConfig(db=None, request=None).get_visualization_enabled() is False
    assert (
        WebToolConfig(
            db=None, request=None, visualization_enabled=False
        ).get_visualization_enabled()
        is False
    )
    assert (
        WebToolConfig(
            db=None, request=None, visualization_enabled=True
        ).get_visualization_enabled()
        is True
    )
    assert (
        WebToolConfig(
            db=None, request=None, visualization_enabled=1
        ).get_visualization_enabled()
        is False
    )
    assert (
        WebToolConfig(
            db=None,
            request=None,
            visualization_enabled=True,
            parent_task_id="parent-task",
        ).get_visualization_enabled()
        is False
    )
