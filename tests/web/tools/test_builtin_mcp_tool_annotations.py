"""Every builtin MCP tool declares whether it reads or writes."""

import importlib

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app_rows

_PACKAGE = "xagent.web.tools.mcp."
# Annotated in a follow-up change; strict xfail makes it drop each entry once done.
_PENDING = frozenset(
    _PACKAGE + name
    for name in (
        "jira jira_ticket linear linkedin magento meta_ads mixpanel myob onedrive "
        "outlook planner posthog powerpoint salesforce sharepoint shopify slack "
        "stripe teams whatsapp word zendesk zoom"
    ).split()
)


def _builtin_modules() -> list[str]:
    modules = set()
    for row in get_builtin_public_mcp_app_rows():
        args = (row.get("launch_config") or {}).get("args") or []
        modules.update(a for a in args if str(a).startswith(_PACKAGE))
    return sorted(modules)


def _low_level_server(module):
    server = getattr(module, "mcp", None)
    if server is not None:
        return server._mcp_server
    return module.app


def test_registry_lists_builtin_servers():
    assert len(_builtin_modules()) >= 40


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "module_name",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(strict=True, reason="not annotated yet"),
        )
        if name in _PENDING
        else name
        for name in _builtin_modules()
    ],
)
async def test_every_tool_declares_read_or_write(module_name):
    module = importlib.import_module(module_name)
    async with create_connected_server_and_client_session(
        _low_level_server(module)
    ) as session:
        tools = (await session.list_tools()).tools

    assert tools
    undeclared = sorted(
        tool.name
        for tool in tools
        if tool.annotations is None
        or (
            tool.annotations.readOnlyHint is not True
            and tool.annotations.destructiveHint is None
        )
    )
    contradictory = sorted(
        tool.name
        for tool in tools
        if tool.annotations is not None
        and tool.annotations.readOnlyHint is True
        and tool.annotations.destructiveHint is True
    )
    assert undeclared == []
    assert contradictory == []
