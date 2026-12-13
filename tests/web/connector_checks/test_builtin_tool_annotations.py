"""Every builtin MCP tool declares whether it reads or writes."""

import pytest

from tests.web.connector_checks.builtin_servers import module_name, registered_tools
from xagent.core.tools.adapters.vibe.mcp_error_envelope import IN_REPO_SERVER_PACKAGE
from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app_rows

# Annotated in a follow-up change; strict xfail makes it drop each entry once done.
_PENDING = frozenset(
    f"{IN_REPO_SERVER_PACKAGE}.{name}"
    for name in (
        "jira jira_ticket linear linkedin magento meta_ads mixpanel myob onedrive "
        "outlook planner posthog powerpoint salesforce sharepoint shopify slack "
        "stripe teams whatsapp word zendesk zoom"
    ).split()
)


def _in_repo_modules() -> list[str]:
    names = (module_name(row) for row in get_builtin_public_mcp_app_rows())
    return sorted(
        {n for n in names if n and n.startswith(f"{IN_REPO_SERVER_PACKAGE}.")}
    )


def test_registry_lists_in_repo_servers():
    assert len(_in_repo_modules()) >= 40


def test_pending_modules_are_in_the_registry():
    assert _PENDING <= set(_in_repo_modules())


@pytest.mark.parametrize(
    "server_module",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(
                strict=True, raises=AssertionError, reason="not annotated yet"
            ),
        )
        if name in _PENDING
        else name
        for name in _in_repo_modules()
    ],
)
def test_every_tool_declares_read_or_write(server_module):
    tools = registered_tools(server_module)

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
    without_repeat_hint = sorted(
        tool.name
        for tool in tools
        if tool.annotations is not None
        and tool.annotations.readOnlyHint is not True
        and tool.annotations.idempotentHint is None
    )
    contradictory = sorted(
        tool.name
        for tool in tools
        if tool.annotations is not None
        and tool.annotations.readOnlyHint is True
        and tool.annotations.destructiveHint is True
    )
    assert undeclared == []
    assert without_repeat_hint == []
    assert contradictory == []
