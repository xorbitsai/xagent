"""Tests for :class:`ToolSelectionSpec` and the registry/creator
short-circuits it enables.

Background:
    Issue #427 observed that the agent setup path called
    ``ToolFactory.create_all_tools`` three times per task, each building
    the full ~52-tool default set. One of those calls (chat.py:872)
    existed purely to extract tool names by category from the pre-built
    list. ``ToolSelectionSpec`` lets the factory and individual creators
    short-circuit when an agent only needs a subset of categories /
    MCP servers / Custom APIs / published agents.

What these tests pin:
    * Spec semantics (``includes_*`` helpers) — both presence/absence
      and the empty-set "explicit exclusion" cases.
    * Registry-level skip in ``create_registered_tools`` — creators
      with declared categories that don't intersect the spec are not
      dispatched at all.
    * Dynamic creator short-circuits — MCP / Custom API / Image /
      Audio / Published Agent creators return ``[]`` early on spec
      exclusion, *without* invoking the DB / network calls their
      normal paths require. Asserted via call-count on the mocked
      config methods.
    * Backward compat — ``spec is None`` reverts every code path to
      the pre-spec "build everything" behavior.
    * ``allowed_tools=[]`` semantic fix in ``ToolFactory.create_all_tools``
      — an explicitly empty allowed_tools list now filters to an
      empty tool set instead of leaking the full default set through
      with only a warning logged.
"""

from __future__ import annotations

import re
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path
from typing import List
from unittest.mock import AsyncMock, MagicMock

import pytest

from xagent.core.tools.adapters.vibe.config import (
    ACTOR_STDIO_SESSION_RUNTIME_UNAVAILABLE_REASON,
    ACTOR_STDIO_SHADOWED_REASON,
    BaseToolConfig,
    MCPConfigLoadError,
    MCPFailurePolicy,
    MCPToolLoadSummary,
    MCPUnavailableSummary,
    RequiredMCPUnavailableError,
)
from xagent.core.tools.adapters.vibe.factory import ToolFactory, ToolRegistry
from xagent.core.tools.adapters.vibe.mcp_adapter import UnavailableMCPTool
from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

# ----- Spec helper semantics ---------------------------------------------


def test_spec_default_includes_everything():
    """A bare ``ToolSelectionSpec()`` carries no restrictions: every
    helper returns True so the legacy "build everything" path runs."""
    spec = ToolSelectionSpec()
    assert spec.includes_category("basic_tools") is True
    assert spec.includes_category("mcp") is True
    assert spec.includes_mcp() is True
    assert spec.includes_custom_api() is True
    assert spec.includes_published_agent() is True


def test_spec_categories_restricts_category():
    spec = ToolSelectionSpec(categories=frozenset({"basic_tools", "file"}))
    assert spec.includes_category("basic_tools") is True
    assert spec.includes_category("web_tools") is False
    assert spec.includes_category("file") is True
    assert spec.includes_category("mcp") is False


def test_spec_categories_empty_set_excludes_all():
    """Empty frozenset is explicit "no categories allowed" -- distinct
    from None which means "no restriction"."""
    spec = ToolSelectionSpec(categories=frozenset())
    assert spec.includes_category("basic_tools") is False
    assert spec.includes_category("anything") is False


def test_spec_includes_mcp_when_category_present():
    spec = ToolSelectionSpec(categories=frozenset({"mcp"}))
    assert spec.includes_mcp() is True


def test_spec_scoped_server_includes_mcp_without_plain_category():
    """A scoped server (``mcp_servers``) drives the MCP creator even when
    the plain ``"mcp"`` category is absent -- that is exactly the
    ``mcp:<server>`` intent (categories and mcp_servers are orthogonal)."""
    spec = ToolSelectionSpec(
        categories=frozenset({"basic_tools"}),
        mcp_servers=frozenset({"Gmail"}),
    )
    assert spec.includes_mcp() is True


def test_spec_excludes_mcp_on_empty_server_set():
    """Empty mcp_servers frozenset == explicit "no MCP tools",
    regardless of categories."""
    spec = ToolSelectionSpec(
        categories=frozenset({"mcp"}),
        mcp_servers=frozenset(),
    )
    assert spec.includes_mcp() is False


def test_spec_published_agent_empty_set_excludes():
    spec = ToolSelectionSpec(published_agent_ids=frozenset())
    assert spec.includes_published_agent() is False


# ----- from_raw drops the non-assignable "agent" category (issue #802) ----


def test_from_raw_drops_agent_category_but_keeps_others():
    """Legacy agents saved with ``agent`` lose only that entry: the rest
    of their selection keeps working, and no delegation is dispatched."""
    spec = ToolSelectionSpec.from_raw(tool_categories=["basic_tools", "agent"])
    assert spec.categories == frozenset({"basic_tools"})
    assert spec.includes_published_agent() is False


def test_from_raw_agent_only_categories_resolve_to_none():
    """An agent whose ONLY category was ``agent`` now selects zero tools."""
    spec = ToolSelectionSpec.from_raw(tool_categories=["agent"])
    assert spec.is_none()


def test_from_raw_unconfigured_all_mode_keeps_published_agent_dispatch():
    """Default chat (no agent selected → ``tool_categories=None``) stays in
    ALL mode and keeps its agent tools — issue #802 only narrows the
    configured-agent BY_CATEGORIES path."""
    spec = ToolSelectionSpec.from_raw(tool_categories=None)
    assert spec.is_all()
    assert spec.includes_published_agent() is True


def test_from_raw_dropped_agent_category_keeps_workforce_injection():
    """Workforce delegation is declared by ``published_agent_ids`` +
    ``name_allowlist``, never by the ``agent`` category — dropping the
    category must not disturb the injection."""
    spec = ToolSelectionSpec.from_raw(
        tool_categories=["agent"],
        published_agent_ids=[42],
        name_allowlist={"agent_42"},
    )
    assert spec.includes_published_agent() is True
    assert spec.published_agent_ids == frozenset({42})


# ----- ToolRegistry registry-level skip ----------------------------------


@pytest.fixture
def isolated_registry():
    """Snapshot and restore ``ToolRegistry._tool_creators`` so the
    in-place mutations these tests do don't leak into other test
    modules that depend on the production creator list.
    """
    saved = list(ToolRegistry._tool_creators)
    saved_imported = ToolRegistry._modules_imported
    ToolRegistry._tool_creators = []
    # ``_modules_imported = True`` so create_registered_tools doesn't
    # re-import the production modules and shadow our test fixtures.
    ToolRegistry._modules_imported = True
    try:
        yield ToolRegistry
    finally:
        ToolRegistry._tool_creators = saved
        ToolRegistry._modules_imported = saved_imported


class _FakeConfig:
    """Stand-in for ``BaseToolConfig`` carrying only the attributes /
    methods the factory's spec-skip logic reads. Avoids the
    abstract-method burden of subclassing BaseToolConfig for these
    unit tests."""

    def __init__(self, selection_spec: ToolSelectionSpec | None = None):
        self._tool_selection_spec = selection_spec

    def get_tool_selection_spec(self):  # noqa: D401
        return self._tool_selection_spec

    def get_sandbox(self):  # noqa: D401
        return None

    def get_workspace_config(self):  # noqa: D401
        return None

    def get_max_output_length(self):  # noqa: D401
        return None

    def get_max_field_count(self):  # noqa: D401
        return None

    def get_max_recursion_depth(self):  # noqa: D401
        return None


async def test_registry_runs_all_creators_when_spec_none(isolated_registry):
    """Backward-compat path: ``spec=None`` (or no spec attribute) means
    every registered creator runs, regardless of declared categories."""
    basic = AsyncMock(return_value=[MagicMock(name="basic_tool")])
    basic.__name__ = "basic_creator"
    file_c = AsyncMock(return_value=[MagicMock(name="file_tool")])
    file_c.__name__ = "file_creator"
    isolated_registry.register(basic, categories={"basic_tools"})
    isolated_registry.register(file_c, categories={"file"})

    tools = await isolated_registry.create_registered_tools(_FakeConfig(None))

    assert basic.await_count == 1
    assert file_c.await_count == 1
    assert len(tools) == 2


async def test_registry_skips_creator_when_categories_disjoint(isolated_registry):
    """``spec.categories={"basic_tools"}`` skips the file creator at the
    registry level -- the creator callable is never awaited."""
    basic = AsyncMock(return_value=[MagicMock(name="basic_tool")])
    basic.__name__ = "basic_creator"
    file_c = AsyncMock(return_value=[MagicMock(name="file_tool")])
    file_c.__name__ = "file_creator"
    isolated_registry.register(basic, categories={"basic_tools"})
    isolated_registry.register(file_c, categories={"file"})

    spec = ToolSelectionSpec(categories=frozenset({"basic_tools"}))
    tools = await isolated_registry.create_registered_tools(_FakeConfig(spec))

    assert basic.await_count == 1
    assert file_c.await_count == 0  # registry-level skip
    assert len(tools) == 1


async def test_registry_runs_published_agent_creator_for_workforce_extras(
    isolated_registry,
):
    """Workforce injects specific worker agent tools by name, without
    selecting the whole ``agent`` category. The registry must still dispatch
    only the published-agent creator so the final name filter can keep the
    injected worker tool.
    """
    basic = AsyncMock(return_value=[_mock_tool("calc", "basic_tools")])
    basic.__name__ = "basic_creator"
    published_agents = AsyncMock(return_value=[_mock_tool("agent_42", "agent")])
    published_agents.__name__ = "create_agent_tools"
    agent_management = AsyncMock(return_value=[_mock_tool("create_agent", "agent")])
    agent_management.__name__ = "create_create_agent_tool"
    isolated_registry.register(basic, categories={"basic_tools"})
    isolated_registry.register(
        published_agents,
        categories={"agent"},
        selection_gate="published_agent",
    )
    isolated_registry.register(agent_management, categories={"agent"})

    spec = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"],
        published_agent_ids=[42],  # dispatch: run the published-agent creator
        name_allowlist={"agent_42"},  # filter: keep this worker tool
    )
    tools = await isolated_registry.create_registered_tools(_FakeConfig(spec))

    assert basic.await_count == 1
    assert published_agents.await_count == 1
    assert agent_management.await_count == 0
    assert [tool.name for tool in tools] == ["calc", "agent_42"]


async def test_registry_skips_agent_creators_for_legacy_agent_category(
    isolated_registry,
):
    """A legacy configured agent whose saved categories still contain
    ``agent`` gets neither published-agent delegation tools nor agent
    management tools at runtime (issue #802) — the creators are never
    awaited, while the rest of its selection builds normally."""
    basic = AsyncMock(return_value=[_mock_tool("calc", "basic_tools")])
    basic.__name__ = "basic_creator"
    published_agents = AsyncMock(return_value=[_mock_tool("agent_42", "agent")])
    published_agents.__name__ = "create_agent_tools"
    agent_management = AsyncMock(return_value=[_mock_tool("create_agent", "agent")])
    agent_management.__name__ = "create_create_agent_tool"
    isolated_registry.register(basic, categories={"basic_tools"})
    isolated_registry.register(
        published_agents,
        categories={"agent"},
        selection_gate="published_agent",
    )
    isolated_registry.register(agent_management, categories={"agent"})

    spec = ToolSelectionSpec.from_raw(tool_categories=["basic_tools", "agent"])
    tools = await isolated_registry.create_registered_tools(_FakeConfig(spec))

    assert basic.await_count == 1
    assert published_agents.await_count == 0
    assert agent_management.await_count == 0
    assert [tool.name for tool in tools] == ["calc"]


async def test_factory_worker_only_mode_keeps_only_injected_agent_tools(
    isolated_registry,
):
    """Workforce managers with no ordinary categories should only expose
    injected worker agent tools, not the full default tool set.
    """
    basic = AsyncMock(return_value=[_mock_tool("exa_web_search", "basic_tools")])
    basic.__name__ = "basic_creator"
    published_agents = AsyncMock(
        return_value=[
            _mock_tool("agent_42", "agent"),
            _mock_tool("agent_99", "agent"),
        ]
    )
    published_agents.__name__ = "create_agent_tools"
    agent_management = AsyncMock(return_value=[_mock_tool("create_agent", "agent")])
    agent_management.__name__ = "create_create_agent_tool"
    isolated_registry.register(basic, categories={"basic_tools"})
    isolated_registry.register(
        published_agents,
        categories={"agent"},
        selection_gate="published_agent",
    )
    isolated_registry.register(agent_management, categories={"agent"})

    spec = ToolSelectionSpec.from_raw(
        tool_categories=[],
        published_agent_ids=[42],  # dispatch: run the published-agent creator
        name_allowlist={"agent_42"},  # filter: keep this worker tool
        extras_only_when_unconfigured=True,
    )
    tools = await ToolFactory.create_all_tools(
        _FakeConfig(spec),
        apply_user_override_filter=False,
    )

    assert basic.await_count == 0
    assert published_agents.await_count == 1
    assert agent_management.await_count == 0
    assert [tool.name for tool in tools] == ["agent_42"]


async def test_registry_always_runs_creator_without_declared_categories(
    isolated_registry,
):
    """Dynamic creators register without ``categories=`` so the registry
    can't statically determine whether they're needed. The registry
    runs them unconditionally; the creator itself must short-circuit
    internally on the spec.
    """
    dyn = AsyncMock(return_value=[])
    dyn.__name__ = "dynamic_creator"
    isolated_registry.register(dyn)  # no categories=

    spec = ToolSelectionSpec(categories=frozenset({"basic_tools"}))
    await isolated_registry.create_registered_tools(_FakeConfig(spec))

    assert dyn.await_count == 1


# ----- MCP per-server filter (creator-internal short-circuit) ------------


class _MCPConfig:
    """Config returning a fixed list of MCP server config dicts so the
    creator's filter path is exercised against a known input. Matches
    the production shape (list of ``{"name": ..., "transport": ..., ...}``)
    closely enough for the per-server filter check."""

    def __init__(
        self,
        servers: List[dict],
        selection_spec: ToolSelectionSpec | None = None,
        failure_policy: MCPFailurePolicy = MCPFailurePolicy.BEST_EFFORT,
        observer_error: Exception | None = None,
        load_error: MCPConfigLoadError | None = None,
    ):
        self._servers = servers
        self._tool_selection_spec = selection_spec
        self._failure_policy = failure_policy
        self._observer_error = observer_error
        self._load_error = load_error
        self.load_summaries: list[MCPToolLoadSummary] = []

    def get_tool_selection_spec(self):
        return self._tool_selection_spec

    async def get_mcp_server_configs(self):
        if self._load_error is not None:
            raise self._load_error
        return self._servers

    def get_sandbox(self):
        return None

    def get_mcp_failure_policy(self):
        return self._failure_policy

    async def emit_mcp_load_summary(self, summary: MCPToolLoadSummary) -> None:
        self.load_summaries.append(summary)
        if self._observer_error is not None:
            raise self._observer_error


def test_mcp_failure_policy_defaults_to_best_effort() -> None:
    assert (
        BaseToolConfig.get_mcp_failure_policy(object()) is MCPFailurePolicy.BEST_EFFORT
    )


def test_mcp_load_summary_is_immutable_and_has_only_safe_fields() -> None:
    summary = MCPToolLoadSummary(
        requested_servers=("Gmail",),
        loaded_servers=("Gmail",),
        failures=(),
        successful_tool_count=1,
    )

    with pytest.raises(FrozenInstanceError):
        summary.successful_tool_count = 2  # type: ignore[misc]

    assert set(asdict(summary)) == {
        "requested_servers",
        "loaded_servers",
        "failures",
        "successful_tool_count",
    }


def test_required_mcp_error_message_does_not_expose_summary_values() -> None:
    class _StringSubclass(str):
        pass

    error = RequiredMCPUnavailableError(
        [
            # Exact built-in strings are retained only in structured data.
            # Subclasses are rejected at this boundary.
            MCPUnavailableSummary.from_values(
                "secret-like-server-name", "not_an_allowlisted_reason"
            ),
            MCPUnavailableSummary.from_values(
                _StringSubclass("hidden"), _StringSubclass("initialize")
            ),
        ]
    )

    assert str(error) == "Required MCP servers are unavailable: mcp_server_unavailable."
    assert "secret-like-server-name" not in str(error)
    assert "hidden" not in str(error)
    assert error.summaries[0].reason == "mcp_server_unavailable"
    assert error.summaries[1].server_name == "MCP server"
    assert error.summaries[1].reason == "mcp_server_unavailable"


def test_required_mcp_error_message_names_reason_and_status_only() -> None:
    error = RequiredMCPUnavailableError(
        [
            MCPUnavailableSummary.from_values(
                "secret-like-server-name",
                "auth_rejected",
                cause_type="HTTPStatusError",
                status_code=403,
            ),
            MCPUnavailableSummary.from_values("other-server", "initialize"),
            # Same reason and status as the first entry: named once.
            MCPUnavailableSummary.from_values(
                "third-server", "auth_rejected", status_code=403
            ),
        ]
    )

    assert str(error) == (
        "Required MCP servers are unavailable: auth_rejected (HTTP 403), initialize."
    )
    assert "secret-like-server-name" not in str(error)
    assert "HTTPStatusError" not in str(error)
    assert error.summaries[0].status_code == 403
    assert error.summaries[0].cause_type == "HTTPStatusError"


@pytest.mark.parametrize(
    "reason",
    [
        ACTOR_STDIO_SHADOWED_REASON,
        ACTOR_STDIO_SESSION_RUNTIME_UNAVAILABLE_REASON,
    ],
)
def test_actor_stdio_unavailable_reasons_are_public_safe(reason: str) -> None:
    assert MCPUnavailableSummary.from_values("PostHog", reason).reason == reason


async def test_registry_preserves_required_mcp_errors(isolated_registry):
    error = RequiredMCPUnavailableError(
        [MCPUnavailableSummary.from_values("Gmail", "oauth_token_required")]
    )

    async def fail_creator(config):
        raise error

    fail_creator.__name__ = "fail_creator"
    isolated_registry.register(fail_creator)

    with pytest.raises(RequiredMCPUnavailableError) as exc_info:
        await isolated_registry.create_registered_tools(_FakeConfig(None))

    assert exc_info.value is error


async def test_mcp_best_effort_keeps_unavailable_tool(monkeypatch):
    from xagent.core.tools.adapters.vibe import mcp_tools

    unavailable = UnavailableMCPTool(
        server_name="Gmail",
        server_id=1,
        reason="oauth_token_required",
    )

    async def _fake_create(mcp_configs, sandbox=None):
        return [unavailable]

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )

    tools = await mcp_tools.create_mcp_tools(_MCPConfig([{"name": "Gmail"}]))

    assert tools == [unavailable]


async def test_mcp_summary_reports_partial_success_and_same_server_failure(
    monkeypatch,
):
    from xagent.core.tools.adapters.vibe import mcp_tools

    class _LoadedTool:
        source_server = "gmail"

    gmail_failure = UnavailableMCPTool(
        server_name="Gmail",
        server_id=1,
        reason="adapter_construction",
    )
    slack_failure = UnavailableMCPTool(
        server_name="Slack",
        server_id=2,
        reason="initialize",
    )

    async def _fake_create(mcp_configs, sandbox=None):
        return [_LoadedTool(), gmail_failure, gmail_failure, slack_failure]

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )
    config = _MCPConfig([{"name": "Gmail"}, {"name": "Slack"}])

    tools = await mcp_tools.create_mcp_tools(config)

    assert len(tools) == 4
    assert config.load_summaries == [
        MCPToolLoadSummary(
            requested_servers=("Gmail", "Slack"),
            loaded_servers=("Gmail",),
            failures=(
                MCPUnavailableSummary("Gmail", "adapter_construction"),
                MCPUnavailableSummary("Slack", "initialize"),
            ),
            successful_tool_count=1,
        )
    ]


async def test_mcp_summary_marks_each_requested_server_without_tools(monkeypatch):
    from xagent.core.tools.adapters.vibe import mcp_tools

    async def _fake_create(mcp_configs, sandbox=None):
        return []

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )
    config = _MCPConfig([{"name": "Gmail"}, {"name": "Slack"}])

    assert await mcp_tools.create_mcp_tools(config) == []
    assert config.load_summaries[0].failures == (
        MCPUnavailableSummary("Gmail", "no_tools_returned"),
        MCPUnavailableSummary("Slack", "no_tools_returned"),
    )


async def test_mcp_scoped_selection_with_no_configs_emits_before_strict_failure():
    from xagent.core.tools.adapters.vibe import mcp_tools

    config = _MCPConfig(
        [],
        selection_spec=ToolSelectionSpec.from_raw(tool_categories=["mcp:Gmail"]),
        failure_policy=MCPFailurePolicy.STRICT,
    )

    with pytest.raises(RequiredMCPUnavailableError) as exc_info:
        await mcp_tools.create_mcp_tools(config)

    expected_failure = MCPUnavailableSummary("gmail", "no_tools_returned")
    assert exc_info.value.summaries == (expected_failure,)
    assert config.load_summaries == [
        MCPToolLoadSummary(
            requested_servers=("gmail",),
            loaded_servers=(),
            failures=(expected_failure,),
            successful_tool_count=0,
        )
    ]


async def test_mcp_plain_selection_with_no_configs_emits_zero_summary():
    from xagent.core.tools.adapters.vibe import mcp_tools

    config = _MCPConfig(
        [],
        selection_spec=ToolSelectionSpec.from_raw(tool_categories=["mcp"]),
    )

    assert await mcp_tools.create_mcp_tools(config) == []
    assert config.load_summaries == [MCPToolLoadSummary()]


@pytest.mark.parametrize("policy", list(MCPFailurePolicy))
async def test_mcp_config_scan_failure_uses_shared_failure_policy(
    policy: MCPFailurePolicy,
):
    from xagent.core.tools.adapters.vibe import mcp_tools

    config = _MCPConfig(
        [],
        selection_spec=ToolSelectionSpec.from_raw(tool_categories=["mcp"]),
        failure_policy=policy,
        load_error=MCPConfigLoadError(),
    )

    if policy is MCPFailurePolicy.STRICT:
        with pytest.raises(RequiredMCPUnavailableError) as exc_info:
            await mcp_tools.create_mcp_tools(config)
        failures = exc_info.value.summaries
    else:
        tools = await mcp_tools.create_mcp_tools(config)
        assert len(tools) == 1
        assert isinstance(tools[0], UnavailableMCPTool)
        failures = config.load_summaries[0].failures

    expected_failure = MCPUnavailableSummary("MCP server", "config_load_failed")
    assert failures == (expected_failure,)
    assert config.load_summaries == [
        MCPToolLoadSummary(
            requested_servers=("MCP server",),
            loaded_servers=(),
            failures=(expected_failure,),
            successful_tool_count=0,
        )
    ]


async def test_scoped_mcp_config_load_failure_applies_selection_before_strict_policy():
    from xagent.core.tools.adapters.vibe import mcp_tools

    config = _MCPConfig(
        [],
        selection_spec=ToolSelectionSpec.from_raw(tool_categories=["mcp:Gmail"]),
        failure_policy=MCPFailurePolicy.STRICT,
        load_error=MCPConfigLoadError(["Gmail", "Slack"]),
    )

    with pytest.raises(RequiredMCPUnavailableError) as exc_info:
        await mcp_tools.create_mcp_tools(config)

    expected_failure = MCPUnavailableSummary("Gmail", "config_load_failed")
    assert exc_info.value.summaries == (expected_failure,)
    assert config.load_summaries[0].requested_servers == ("Gmail",)
    assert config.load_summaries[0].failures == (expected_failure,)


@pytest.mark.parametrize("policy", list(MCPFailurePolicy))
async def test_mcp_observer_failure_never_changes_policy_outcome(
    monkeypatch,
    caplog,
    policy: MCPFailurePolicy,
):
    from xagent.core.tools.adapters.vibe import mcp_tools

    unavailable = UnavailableMCPTool(
        server_name="Gmail",
        server_id=1,
        reason="oauth_token_required",
    )

    async def _fake_create(mcp_configs, sandbox=None):
        return [unavailable]

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )
    config = _MCPConfig(
        [{"name": "Gmail", "config": {"token": "never-log-this"}}],
        failure_policy=policy,
        observer_error=RuntimeError("authorization=never-log-this"),
    )

    if policy is MCPFailurePolicy.STRICT:
        with pytest.raises(RequiredMCPUnavailableError):
            await mcp_tools.create_mcp_tools(config)
    else:
        assert await mcp_tools.create_mcp_tools(config) == [unavailable]

    assert len(config.load_summaries) == 1
    serialized = repr(asdict(config.load_summaries[0]))
    assert "never-log-this" not in serialized
    assert "authorization" not in serialized
    assert "never-log-this" not in caplog.text
    assert "RuntimeError" in caplog.text


async def test_mcp_observer_descriptor_failure_is_best_effort(
    monkeypatch,
    caplog,
):
    from xagent.core.tools.adapters.vibe import mcp_tools

    class _DescriptorFailureConfig(_MCPConfig):
        @property
        def emit_mcp_load_summary(self):
            raise RuntimeError("descriptor-secret")

    async def _fake_create(mcp_configs, sandbox=None):
        return []

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )
    config = _DescriptorFailureConfig([{"name": "Gmail"}])

    assert await mcp_tools.create_mcp_tools(config) == []
    assert "descriptor-secret" not in caplog.text
    assert "RuntimeError" in caplog.text


async def test_mcp_strict_policy_applies_after_server_selection(monkeypatch):
    from xagent.core.tools.adapters.vibe import mcp_tools

    unavailable = UnavailableMCPTool(
        server_name="Gmail",
        server_id=1,
        reason="oauth_token_required",
    )

    async def _fake_create(mcp_configs, sandbox=None):
        assert [config["name"] for config in mcp_configs] == ["Gmail"]
        return [unavailable]

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )
    config = _MCPConfig(
        [{"name": "Gmail"}, {"name": "Slack"}],
        selection_spec=ToolSelectionSpec.from_raw(tool_categories=["mcp:Gmail"]),
        failure_policy=MCPFailurePolicy.STRICT,
    )

    with pytest.raises(RequiredMCPUnavailableError) as exc_info:
        await mcp_tools.create_mcp_tools(config)

    assert [(item.server_name, item.reason) for item in exc_info.value.summaries] == [
        ("Gmail", "oauth_token_required")
    ]
    assert "Slack" not in str(exc_info.value)


async def test_mcp_strict_policy_rejects_empty_result_for_selected_configs(
    monkeypatch,
):
    from xagent.core.tools.adapters.vibe import mcp_tools

    async def _fake_create(mcp_configs, sandbox=None):
        return []

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )
    config = _MCPConfig([{"name": "Gmail"}], failure_policy=MCPFailurePolicy.STRICT)

    with pytest.raises(RequiredMCPUnavailableError) as exc_info:
        await mcp_tools.create_mcp_tools(config)

    assert exc_info.value.summaries[0].reason == "no_tools_returned"


async def test_mcp_per_server_filter_skips_non_matching_configs(monkeypatch):
    """A server-only selection (``mcp:Gmail``) must filter ``mcp_configs``
    via ``spec.scoped_mcp_servers()`` BEFORE handing them to
    ``_create_mcp_tools_from_configs`` -- the latter does the network
    session-initialize work whose cost we want to avoid.

    The factory call inside the creator is patched so we can assert
    the filtered config list it actually receives, without spinning up
    real MCP sessions.
    """
    from xagent.core.tools.adapters.vibe import mcp_tools
    from xagent.core.tools.adapters.vibe.factory import ToolFactory

    received = []

    async def _fake_create(mcp_configs, sandbox=None):
        received.append(mcp_configs)
        return []

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )

    servers = [
        {"name": "Gmail"},
        {"name": "Google Drive"},
        {"name": "Slack"},
    ]
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp:Gmail"])
    cfg = _MCPConfig(servers, selection_spec=spec)

    await mcp_tools.create_mcp_tools(cfg)

    assert len(received) == 1
    assert [c["name"] for c in received[0]] == ["Gmail"]


async def test_mcp_per_server_filter_normalizes_whitespace(monkeypatch):
    """Server names with spaces or hyphens are normalized to underscores
    on both sides (chat.py's spec builder, mcp_adapter's tool naming).
    The per-server filter must apply the same normalization so a
    ``mcp:Google Drive`` user selection matches a server config whose
    actual stored name is ``Google Drive``."""
    from xagent.core.tools.adapters.vibe import mcp_tools
    from xagent.core.tools.adapters.vibe.factory import ToolFactory

    received = []

    async def _fake_create(mcp_configs, sandbox=None):
        received.append(mcp_configs)
        return []

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )

    servers = [
        {"name": "Google Drive"},
        {"name": "Slack"},
    ]
    # from_raw normalizes "Google Drive" -> "google_drive" on the selector
    # side; the filter normalizes the config name the same way.
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp:Google Drive"])
    cfg = _MCPConfig(servers, selection_spec=spec)

    await mcp_tools.create_mcp_tools(cfg)

    assert len(received) == 1
    assert [c["name"] for c in received[0]] == ["Google Drive"]


async def test_mcp_per_server_filter_empty_match_short_circuits(monkeypatch):
    """If the spec's ``mcp_servers`` set has no overlap with the active
    server list, the creator must return early WITHOUT calling
    ``_create_mcp_tools_from_configs`` -- otherwise we'd still pay the
    network-init cost for an empty filtered set."""
    from xagent.core.tools.adapters.vibe import mcp_tools
    from xagent.core.tools.adapters.vibe.factory import ToolFactory

    call_count = 0

    async def _fake_create(mcp_configs, sandbox=None):
        nonlocal call_count
        call_count += 1
        return []

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )

    servers = [{"name": "Slack"}]
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp:Gmail"])
    cfg = _MCPConfig(servers, selection_spec=spec)

    result = await mcp_tools.create_mcp_tools(cfg)

    assert result == []
    assert call_count == 0  # short-circuit, no factory call


async def test_mcp_parent_category_forwards_all_servers(monkeypatch):
    """Parent/child rule (③): when the plain ``"mcp"`` parent is present
    alongside a ``mcp:<server>`` child, ``scoped_mcp_servers()`` returns
    ``None`` (no restriction), so the pre-build filter forwards EVERY
    server -- consistent with ``compute_allowed_names`` admitting all MCP
    tools. The earlier behavior wrongly initialized only the child server."""
    from xagent.core.tools.adapters.vibe import mcp_tools
    from xagent.core.tools.adapters.vibe.factory import ToolFactory

    received = []

    async def _fake_create(mcp_configs, sandbox=None):
        received.append(mcp_configs)
        return []

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )

    servers = [{"name": "Gmail"}, {"name": "Slack"}]
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp", "mcp:Gmail"])
    assert spec.scoped_mcp_servers() is None
    cfg = _MCPConfig(servers, selection_spec=spec)

    await mcp_tools.create_mcp_tools(cfg)

    assert len(received) == 1
    assert [c["name"] for c in received[0]] == ["Gmail", "Slack"]


async def test_mcp_no_per_server_filter_when_spec_lacks_servers(monkeypatch):
    """``spec.mcp_servers is None`` means "no per-server restriction";
    the creator must hand every active server's config through
    unfiltered to preserve the backward-compat "all MCP servers" path."""
    from xagent.core.tools.adapters.vibe import mcp_tools
    from xagent.core.tools.adapters.vibe.factory import ToolFactory

    received = []

    async def _fake_create(mcp_configs, sandbox=None):
        received.append(mcp_configs)
        return []

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )

    servers = [{"name": "Gmail"}, {"name": "Slack"}]
    spec = ToolSelectionSpec(categories=frozenset({"mcp"}), mcp_servers=None)
    cfg = _MCPConfig(servers, selection_spec=spec)

    await mcp_tools.create_mcp_tools(cfg)

    assert len(received) == 1
    assert [c["name"] for c in received[0]] == ["Gmail", "Slack"]


async def test_mcp_creator_propagates_connector_runtime_error(monkeypatch):
    from xagent.core.tools.adapters.vibe import mcp_tools
    from xagent.core.tools.adapters.vibe.connector_runtime import (
        ERROR_CONNECTOR_RUNTIME_UNAVAILABLE,
        ConnectorRuntimeError,
    )
    from xagent.core.tools.adapters.vibe.factory import ToolFactory

    runtime_error = ConnectorRuntimeError(
        ERROR_CONNECTOR_RUNTIME_UNAVAILABLE,
        "Connector runtime context is unavailable.",
        details={"reason": "runtime_view_resolution_failed"},
        status_code=503,
    )

    async def _fake_create(mcp_configs, sandbox=None):
        assert [config["name"] for config in mcp_configs] == ["Gmail"]
        raise runtime_error

    monkeypatch.setattr(
        ToolFactory,
        "_create_mcp_tools_from_configs",
        staticmethod(_fake_create),
    )

    cfg = _MCPConfig([{"name": "Gmail"}])

    with pytest.raises(ConnectorRuntimeError) as exc_info:
        await mcp_tools.create_mcp_tools(cfg)

    assert exc_info.value is runtime_error
    assert exc_info.value.status_code == 503


def test_scoped_mcp_servers_parent_child_table() -> None:
    """``scoped_mcp_servers()`` encodes the pre-build restriction in one
    place: frozenset()=none, None=all (parent mcp / ALL), non-empty=scoped."""
    raw = ToolSelectionSpec.from_raw
    # server-only -> scoped to that server (normalized key)
    assert raw(tool_categories=["mcp:Gmail"]).scoped_mcp_servers() == frozenset(
        {"gmail"}
    )
    # plain parent -> unrestricted
    assert raw(tool_categories=["mcp"]).scoped_mcp_servers() is None
    # parent + child -> parent wins (unrestricted)
    assert raw(tool_categories=["mcp", "mcp:Gmail"]).scoped_mcp_servers() is None
    # explicit zero tools (_SpecNone) -> initialize nothing
    assert raw(tool_categories=[]).scoped_mcp_servers() == frozenset()
    # explicit none -> initialize nothing
    assert raw(explicit_none=True).scoped_mcp_servers() == frozenset()
    # category without mcp -> nothing
    assert raw(tool_categories=["basic_tools"]).scoped_mcp_servers() == frozenset()


def test_should_run_creator_mcp_gate_dispatches_server_only() -> None:
    """① regression pin: the MCP creator's ``selection_gate="mcp"`` must
    dispatch on ``spec.includes_mcp()``, NOT category intersection, so a
    server-only ``mcp:Gmail`` spec (categories=frozenset()) still runs it."""
    from xagent.core.tools.adapters.vibe.factory import ToolRegistry

    declared = frozenset({"mcp"})
    server_only = ToolSelectionSpec.from_raw(tool_categories=["mcp:Gmail"])
    assert server_only.categories == frozenset()  # the trap: empty categories
    assert ToolRegistry._should_run_creator(declared, server_only, "mcp") is True

    # A non-MCP selection must still skip the MCP creator.
    basic_only = ToolSelectionSpec.from_raw(tool_categories=["basic_tools"])
    assert ToolRegistry._should_run_creator(declared, basic_only, "mcp") is False

    # Without the gate (category intersection) the server-only spec would
    # wrongly be skipped -- this documents why the gate is required.
    assert ToolRegistry._should_run_creator(declared, server_only, None) is False


# ----- factory.py:194 allowed_tools=[] semantic fix ----------------------


# ``_ConfigWithAllowed`` + the 3 raw-allowed_tools tests it backed are
# OBSOLETE: the factory no longer reads ``config.get_allowed_tools()``
# directly. Same behaviors are now pinned by ``test_factory_*_mode_*``
# above (ALL → keep all, NONE → []  via ``_SpecNone()``, BY_CATEGORIES
# → filter via ``_SpecByCategories.compute_allowed_names``).


# ----- End-to-end: tool_categories → spec → factory dispatch -------------
#
# Reproduces the exact flow real Web/SDK chat traffic uses:
#
#   agents.tool_categories (DB column, list of strings written by the
#   agent builder UI) → chat._build_selection_spec_from_categories →
#   WebToolConfig.selection_spec → ToolFactory.create_all_tools →
#   ToolRegistry registry-level skip + per-creator short-circuit.
#
# The unit tests above pin each layer in isolation; these tests pin the
# composition. The string shapes exercised below match what real
# production agents carry: a small set of plain category names plus
# the ``mcp:<server>`` form for selecting specific MCP servers.


def _make_static_creator(name: str):
    """Build a uniquely-named AsyncMock so post-hoc assertions can tell
    them apart by ``mock.await_count``."""
    fn = AsyncMock(return_value=[])
    fn.__name__ = name
    return fn


@pytest.fixture
def static_creators(isolated_registry, monkeypatch):
    """Register one fake creator per static category that production
    actually uses, with the same categories= annotations the real
    creators carry. Returns the dict so individual tests can assert
    on per-creator dispatch counts.

    Also stubs ``ToolFactory._apply_output_filters`` to a passthrough,
    matching the pattern the per-allowed_tools tests use -- the
    fake creators return empty tool lists which the real output-
    filter pass would attempt to read accessors from the test config
    that the minimal ``_E2EConfig`` doesn't carry.
    """
    creators = {
        "basic_tools": _make_static_creator("basic_creator"),
        "file": _make_static_creator("file_creator"),
        "knowledge": _make_static_creator("knowledge_creator"),
        "browser": _make_static_creator("browser_creator"),
        "image": _make_static_creator("image_creator"),
        "ppt": _make_static_creator("ppt_creator"),
        "vision": _make_static_creator("vision_creator"),
        "database": _make_static_creator("database_creator"),
    }
    for category, creator in creators.items():
        isolated_registry.register(creator, categories={category})
    monkeypatch.setattr(
        ToolFactory, "_apply_output_filters", staticmethod(lambda tools, cfg: tools)
    )
    return creators


class _E2EConfig:
    """Mimics WebToolConfig's surface that the factory + creators read.
    Carries the spec produced by chat.py's helper plus the minimal
    accessors ToolFactory.create_all_tools touches."""

    def __init__(self, selection_spec):
        self._tool_selection_spec = selection_spec

    def get_tool_selection_spec(self):
        return self._tool_selection_spec

    def get_sandbox(self):
        return None

    def get_workspace_config(self):
        return None


async def test_e2e_single_basic_category_skips_all_others(static_creators):
    """The simplest real-prod shape (e.g. agent "Velvet Assistant" =
    ['knowledge', 'basic_tools']): with ``tool_categories=["basic_tools"]`` the
    chat helper produces a spec restricted to {"basic_tools"}, and the
    factory must dispatch *only* the basic creator. All seven other
    static creators stay un-called.
    """
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    spec = ToolSelectionSpec.from_raw(tool_categories=["basic_tools"])
    assert spec is not None
    assert spec.categories == frozenset({"basic_tools"})
    assert spec.mcp_servers is None

    await ToolFactory.create_all_tools(
        _E2EConfig(spec), apply_user_override_filter=False
    )

    assert static_creators["basic_tools"].await_count == 1
    for cat in ("file", "knowledge", "browser", "image", "ppt", "vision", "database"):
        assert static_creators[cat].await_count == 0, (
            f"{cat} creator unexpectedly dispatched"
        )


async def test_e2e_multi_category_dispatches_matching_creators(static_creators):
    """A multi-category prod shape (e.g. agent 258 "Testing" =
    ['basic_tools', 'browser', 'file', 'database', 'image', 'knowledge',
    'vision']): the spec includes all of them, the factory dispatches
    exactly those creators and skips the only category absent from
    the agent's selection (``ppt``)."""
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    spec = ToolSelectionSpec.from_raw(
        tool_categories=[
            "basic_tools",
            "browser",
            "file",
            "database",
            "image",
            "knowledge",
            "vision",
        ]
    )

    await ToolFactory.create_all_tools(
        _E2EConfig(spec), apply_user_override_filter=False
    )

    for cat in (
        "basic_tools",
        "browser",
        "file",
        "database",
        "image",
        "knowledge",
        "vision",
    ):
        assert static_creators[cat].await_count == 1, f"{cat} creator should have run"
    assert static_creators["ppt"].await_count == 0, (
        "ppt creator should have been skipped"
    )


async def test_e2e_mcp_server_form_extracts_servers_and_includes_mcp(static_creators):
    """The ``mcp:<ServerName>`` form populates ``spec.mcp_servers`` ONLY
    (orthogonal to ``categories``): no ``"mcp"``/``"other"`` support
    category is injected, no raw ``mcp:<server>`` string leaks into
    ``categories``. The MCP / Custom-API creators run via
    ``includes_mcp()`` / ``includes_custom_api()`` reading mcp_servers.
    Mimics agent 252 "Email Agent (Sales)_V2" = ['basic_tools', 'file',
    'knowledge', 'mcp:Gmail']."""
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    spec = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools", "file", "knowledge", "mcp:Gmail"]
    )

    # Plain entries land in categories; the server scope lands in
    # mcp_servers. categories carries NO mcp/other/mcp:Gmail.
    assert spec.categories == frozenset({"basic_tools", "file", "knowledge"})
    assert "mcp" not in spec.categories
    assert "other" not in spec.categories
    assert spec.mcp_servers == frozenset({"gmail"})
    assert spec.includes_mcp() is True
    assert spec.includes_custom_api() is True

    # Static fakes only — actually dispatching the real MCP creator is
    # covered by the per-server filter tests above.
    await ToolFactory.create_all_tools(
        _E2EConfig(spec), apply_user_override_filter=False
    )
    assert static_creators["basic_tools"].await_count == 1
    assert static_creators["file"].await_count == 1
    assert static_creators["knowledge"].await_count == 1
    assert static_creators["browser"].await_count == 0
    assert static_creators["image"].await_count == 0


async def test_e2e_mcp_server_name_normalization_matches_prod_shape(static_creators):
    """Production has agents with multi-word and hyphenated MCP server
    names — agent 260 "Inbound Agent" carries 'mcp:Google Calendar'
    and 'mcp:Google Drive' simultaneously. The helper normalizes the
    space-separated names to underscore-separated so the downstream
    per-server filter in mcp_tools.create_mcp_tools (which applies the
    same normalization to the server's stored ``name``) matches."""
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    spec = ToolSelectionSpec.from_raw(
        tool_categories=["mcp:Google Calendar", "mcp:Google Drive", "mcp:HubSpot"]
    )

    # All three server names normalized identically to the way
    # mcp_tools.create_mcp_tools normalizes the prod ``mcp_configs[i]["name"]``
    # field when applying the per-server filter.
    assert spec.mcp_servers == frozenset({"google_calendar", "google_drive", "hubspot"})


async def test_e2e_empty_categories_yields_none_spec(static_creators):
    """``tool_categories=None`` is the backward-compat "unconfigured" path:
    the factory falls through to "build everything" and every registered
    creator is dispatched.

    ``tool_categories=[]`` now means the caller explicitly selected zero
    tools (e.g. a preview agent with no tools configured) and yields
    _SpecNone, which suppresses all tool injection."""
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    # None → _SpecAll (unconfigured legacy agent, all tools).
    assert ToolSelectionSpec.from_raw(tool_categories=None).is_all()
    # [] → _SpecNone (explicitly zero tools).
    assert ToolSelectionSpec.from_raw(tool_categories=[]).is_none()

    await ToolFactory.create_all_tools(
        _E2EConfig(None), apply_user_override_filter=False
    )
    # Every static creator runs.
    for cat in static_creators:
        assert static_creators[cat].await_count == 1, (
            f"{cat} should run on the spec-less backward-compat path"
        )


# ---------------------------------------------------------------------------
# select_allowed_tool_names_from_categories — the SSOT helper that replaces
# inline implementations in chat.py + websocket.py. Pins the
# "empty/None tool_categories → return None (ALL)" contract so legacy
# default agents (whose Agent.tool_categories defaults to []) are not
# silently stripped of every tool.
# ---------------------------------------------------------------------------


def _mock_tool(name: str, category: str, source_server: str | None = None):
    """Build a minimal mock tool with the ``.metadata.category.value`` +
    ``.metadata.source_server`` shape the helper inspects.

    ``source_server`` mirrors what tool generation stamps (the normalized
    originating server identity, or ``None`` for non-server tools). It is
    set explicitly -- a bare ``MagicMock`` attribute would auto-spawn a
    truthy mock and silently match every scoped server.
    """
    from unittest.mock import MagicMock

    tool = MagicMock()
    tool.name = name
    tool.metadata = MagicMock()
    tool.metadata.category = MagicMock()
    tool.metadata.category.value = category
    tool.metadata.source_server = source_server
    return tool


def test_select_allowed_tool_names_none_input_returns_none() -> None:
    """``tool_categories=None`` is the "未配置" sentinel and must map
    to ``None`` (factory's "no name-level restriction" short-circuit).
    """
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    result = ToolSelectionSpec.from_raw(tool_categories=None).compute_allowed_names(
        [_mock_tool("calculator", "basic_tools")],
    )
    assert result is None, (
        "tool_categories=None must yield None (ALL semantics); a non-None "
        "result would inadvertently filter the full default tool set."
    )


def test_select_allowed_tool_names_empty_input_returns_none() -> None:
    """``tool_categories=[]`` means the caller explicitly selected zero
    tools (e.g. a preview agent with no tools configured).
    ``compute_allowed_names`` must return an empty frozenset so the
    factory suppresses all tools, not ``None`` which would keep everything.
    Agents stored with ``tool_categories=None`` in the DB still reach
    ``from_raw`` as ``None`` and get ``_SpecAll`` (all tools).
    """
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    result = ToolSelectionSpec.from_raw(tool_categories=[]).compute_allowed_names(
        [
            _mock_tool("calculator", "basic_tools"),
            _mock_tool("file_read", "file"),
        ],
    )
    assert result == frozenset(), (
        "tool_categories=[] must yield frozenset() (explicit zero tools); "
        "None would let the factory keep every tool."
    )


def test_empty_tool_categories_admits_only_find_app_connection() -> None:
    """An agent with no tools chosen still gets the tool that connects its
    first app, and nothing else -- not even other intrinsic tools."""
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    result = ToolSelectionSpec.from_raw(tool_categories=[]).compute_allowed_names(
        [
            _mock_tool("find_app_connection", "other"),
            _mock_tool("get_current_time", "other"),
            _mock_tool("show_result_card", "other"),
            _mock_tool("calculator", "basic_tools"),
        ],
    )
    assert result == frozenset({"find_app_connection"})


def test_select_allowed_tool_names_plain_category_match() -> None:
    """Plain category entry matches tools whose
    ``metadata.category.value`` equals the entry."""
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    result = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"]
    ).compute_allowed_names(
        [
            _mock_tool("calculator", "basic_tools"),
            _mock_tool("python_executor", "basic_tools"),
            _mock_tool("file_read", "file"),
        ],
    )
    assert sorted(result or []) == ["calculator", "python_executor"]


def test_basic_category_does_not_admit_web_search_tools() -> None:
    """Plain ``basic`` is a capability boundary.

    Existing saved agents that need to preserve old web-search access are
    migrated to include ``web_search`` explicitly instead of broadening this
    steady-state selector.
    """
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    result = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"]
    ).compute_allowed_names(
        [
            _mock_tool("api_call", "basic_tools"),
            _mock_tool("fetch_web_content", "web_tools"),
            _mock_tool("knowledge_search", "knowledge"),
        ],
    )
    assert sorted(result or []) == ["api_call"]


def test_web_search_category_does_not_admit_all_basic_tools() -> None:
    """The compatibility direction is one-way: selecting only web_search
    must not expose unrelated basic tools."""
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    result = ToolSelectionSpec.from_raw(
        tool_categories=["web_tools"]
    ).compute_allowed_names(
        [
            _mock_tool("api_call", "basic_tools"),
            _mock_tool("fetch_web_content", "web_tools"),
        ],
    )
    assert sorted(result or []) == ["fetch_web_content"]


def test_select_allowed_tool_names_mcp_server_form() -> None:
    """``mcp:<server>`` entry matches tools whose structured
    ``metadata.source_server`` equals the normalized server identity.
    """
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    result = ToolSelectionSpec.from_raw(
        tool_categories=["mcp:Gmail"]
    ).compute_allowed_names(
        [
            _mock_tool("mcp_gmail_send_message", "mcp", source_server="gmail"),
            _mock_tool("mcp_gmail_list_messages", "mcp", source_server="gmail"),
            # different server, excluded
            _mock_tool("mcp_slack_send", "mcp", source_server="slack"),
            _mock_tool("calculator", "basic_tools"),  # different category, excluded
        ],
    )
    assert sorted(result or []) == [
        "mcp_gmail_list_messages",
        "mcp_gmail_send_message",
    ]


def test_mcp_server_form_tolerates_stray_whitespace() -> None:
    """``"mcp: Gmail"`` (stray space after the colon) must normalize to
    ``gmail`` on the selector side and still match a tool whose
    ``source_server`` is ``gmail`` -- not ``_gmail`` which would silently
    match nothing."""
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp: Gmail"])
    assert spec.mcp_servers == frozenset({"gmail"})
    result = spec.compute_allowed_names(
        [
            _mock_tool("mcp_gmail_send_message", "mcp", source_server="gmail"),
            _mock_tool("mcp_slack_send", "mcp", source_server="slack"),
        ],
    )
    assert sorted(result or []) == ["mcp_gmail_send_message"]


def test_normalize_mcp_server_name_ssot() -> None:
    """The single normalizer: strip + spaces/hyphens->underscore + lower."""
    from xagent.core.tools.adapters.vibe.selection_spec import (
        normalize_mcp_server_name,
    )

    assert normalize_mcp_server_name(" Gmail ") == "gmail"
    assert normalize_mcp_server_name("Google Drive") == "google_drive"
    assert normalize_mcp_server_name("Hub-Spot") == "hub_spot"


def test_mcp_server_match_is_case_insensitive_vs_real_tool_name() -> None:
    """A lowercase ``mcp:gmail`` selector matches a mixed-case tool. The
    LLM-visible name (``mcp_Gmail_send_message``) keeps the config-name
    case, but matching is on the structured ``source_server`` that
    generation normalized to ``gmail`` -- so case never affects the match
    and the tool name is irrelevant to selection."""
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp:gmail"])
    result = spec.compute_allowed_names(
        # mixed-case LLM name, normalized source_server (real shape)
        [_mock_tool("mcp_Gmail_send_message", "mcp", source_server="gmail")],
    )
    assert sorted(result or []) == ["mcp_Gmail_send_message"]


def test_mcp_server_scope_admits_custom_api_wrapper() -> None:
    """A scoped ``mcp:<server>`` admits the server's Custom-API wrapper
    (``other`` category) the same way as its MCP tools: both carry the same
    structured ``source_server``. Replaces the old name-shape ``==
    api_<server>_call`` match, so a stray space / case in the wrapper name
    can no longer silently drop it."""
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp:Gmail"])
    result = spec.compute_allowed_names(
        [
            _mock_tool("mcp_gmail_send", "mcp", source_server="gmail"),
            _mock_tool("api_Gmail_call", "other", source_server="gmail"),
            _mock_tool("api_slack_call", "other", source_server="slack"),
        ],
    )
    assert sorted(result or []) == ["api_Gmail_call", "mcp_gmail_send"]


def test_server_scope_match_is_independent_of_tool_name() -> None:
    """The match is purely on structured ``source_server`` -- a tool whose
    LLM name shares no prefix with the server is still admitted when its
    generation-stamped ``source_server`` matches, and one that merely looks
    like it belongs (by name) is not, when ``source_server`` differs. This
    is what ends the name-transform edge-case class."""
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp:Gmail"])
    result = spec.compute_allowed_names(
        [
            # Name unrelated to "gmail", but source_server matches -> admit.
            _mock_tool("totally_unrelated_name", "mcp", source_server="gmail"),
            # Name looks gmail-ish, but source_server differs -> reject.
            _mock_tool("mcp_gmail_lookalike", "mcp", source_server="other_srv"),
        ],
    )
    assert sorted(result or []) == ["totally_unrelated_name"]


def test_empty_source_server_never_matches_scope() -> None:
    """A degenerate ``mcp:`` selector (empty server) normalizes to ``""``;
    a tool whose ``source_server`` is empty/whitespace-only also normalizes
    to ``""``. The truthy guard prevents that accidental equality from
    admitting an origin-less tool under a scope."""
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp:"])
    assert spec.mcp_servers == frozenset({""})
    result = spec.compute_allowed_names(
        [
            _mock_tool("mcp_send", "mcp", source_server=""),
            _mock_tool("mcp_gmail_send", "mcp", source_server="gmail"),
        ],
    )
    assert result == frozenset()


def test_select_allowed_tool_names_unknown_mcp_server_yields_empty() -> None:
    """User selected an MCP server whose tools aren't registered (e.g.
    server config exists but no tools loaded). The result is an
    empty allow-list, NOT None -- the user did pick a category, so
    "0 tools" is the correct intent (the factory's ``allowed_tools=[]``
    short-circuit then produces zero tools).

    This case validates that the helper preserves the
    "non-empty input → possibly empty output" branch that distinguishes
    a legitimate 0 tools intent from the unconfigured "build all"
    semantic.
    """
    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    result = ToolSelectionSpec.from_raw(
        tool_categories=["mcp:UnknownServer"]
    ).compute_allowed_names(
        [
            _mock_tool("calculator", "basic_tools"),
            _mock_tool("mcp_gmail_send", "mcp", source_server="gmail"),
        ],
    )
    # Non-empty input with no matches: ``compute_allowed_names`` returns
    # an empty frozenset (BY_CATEGORIES filtered to nothing matched),
    # NOT None (which is the ALL-mode sentinel). Distinct return shapes
    # are load-bearing -- factory L252 differentiates "filter to []" vs
    # "no filter, keep all".
    assert result == frozenset(), (
        "Non-empty input with no matches must return frozenset() "
        "(legitimate 0 tools), not None (ALL); the latter would silently "
        "allow every tool when the user specifically picked an unknown "
        "MCP server."
    )


# ----- ABC sealed-type strict invariants ---------------------------------
#
# These pin the type-level enforcement that replaces the older
# runtime truthiness check on "None vs frozenset() vs frozenset({...})".
# Adding a new abstract method on ToolSelectionSpec forces every
# subclass to implement it -- a missing implementation is caught at
# instantiation time (not silently with a default).


def test_abc_base_cannot_be_instantiated_via_subclass_constructor():
    """Direct ``_SpecAll() / _SpecNone() / _SpecByCategories()``
    construction works -- they are concrete. Only the base ABC
    rejects instantiation, and we verify that via the missing-
    implementation test below (subclass that fails to override an
    abstract method)."""
    from xagent.core.tools.adapters.vibe.selection_spec import (
        _SpecAll,
        _SpecByCategories,
        _SpecNone,
    )

    # Concrete subclasses work.
    assert _SpecAll() is not None
    assert _SpecNone() is not None
    assert _SpecByCategories(categories=frozenset({"basic_tools"})) is not None


def test_abc_subclass_missing_abstract_method_raises_on_instantiation():
    """``@abstractmethod`` enforces mode-dispatch completeness:
    a subclass that fails to implement an abstract method cannot
    be instantiated. This is the type-system replacement for the
    grep test that used to police mode dispatch correctness."""
    from dataclasses import dataclass

    from xagent.core.tools.adapters.vibe.selection_spec import ToolSelectionSpec

    # Define a subclass that misses ``compute_allowed_names``.
    @dataclass(frozen=True)
    class _BadSubclass(ToolSelectionSpec):
        def is_all(self):
            return True

        def is_none(self):
            return False

        def is_by_categories(self):
            return False

        def includes_mcp(self):
            return True

        def includes_custom_api(self):
            return True

        def includes_published_agent(self):
            return True

        # compute_allowed_names deliberately missing -- ABC should
        # reject instantiation.

    with pytest.raises(TypeError, match=r"abstract method.*compute_allowed_names"):
        _BadSubclass()


def test_by_categories_rejects_empty_categories():
    """``_SpecByCategories(categories=frozenset())`` would express
    "BY_CATEGORIES with zero categories" which is semantically
    indistinguishable from NONE mode; ``__post_init__`` rejects it
    to keep modes mutually exclusive and force callers to ``_SpecNone()``.
    """
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecByCategories

    with pytest.raises(ValueError, match="non-empty selection"):
        _SpecByCategories(categories=frozenset())


def test_subclasses_are_frozen():
    """Frozen dataclasses; mutation raises ``FrozenInstanceError``."""
    from dataclasses import FrozenInstanceError

    from xagent.core.tools.adapters.vibe.selection_spec import (
        _SpecAll,
        _SpecByCategories,
        _SpecNone,
    )

    sa = _SpecAll()
    sn = _SpecNone()
    sc = _SpecByCategories(categories=frozenset({"basic_tools"}))

    with pytest.raises(FrozenInstanceError):
        sa.categories = frozenset({"x"})  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        sn.categories = frozenset({"x"})  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        sc.categories = frozenset({"x"})  # type: ignore[misc]


# ----- Mode predicates (explicit replaces implicit) ----------------------


def test_spec_all_mode_predicates():
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecAll

    s = _SpecAll()
    assert s.is_all() is True
    assert s.is_none() is False
    assert s.is_by_categories() is False


def test_spec_none_mode_predicates():
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecNone

    s = _SpecNone()
    assert s.is_all() is False
    assert s.is_none() is True
    assert s.is_by_categories() is False


def test_spec_by_categories_mode_predicates():
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecByCategories

    s = _SpecByCategories(categories=frozenset({"basic_tools"}))
    assert s.is_all() is False
    assert s.is_none() is False
    assert s.is_by_categories() is True


# ----- from_raw single normalizer (4 entry cases) ------------------------


def test_from_raw_none_categories_yields_all_mode():
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecAll

    spec = ToolSelectionSpec.from_raw(tool_categories=None)
    assert isinstance(spec, _SpecAll)


def test_from_raw_empty_categories_yields_none_mode():
    """Explicit empty list means zero tools, not "unconfigured".
    Callers that have no agent context pass ``None`` (→ ``_SpecAll``);
    callers with an agent that has no tools configured pass ``[]``
    (→ ``_SpecNone``) so tools from other agents cannot leak in."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecNone

    spec = ToolSelectionSpec.from_raw(tool_categories=[])
    assert isinstance(spec, _SpecNone)


def test_from_raw_categories_yields_by_categories_mode():
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecByCategories

    spec = ToolSelectionSpec.from_raw(tool_categories=["basic_tools", "file"])
    assert isinstance(spec, _SpecByCategories)
    assert spec.categories == frozenset({"basic_tools", "file"})


def test_from_raw_explicit_none_yields_none_mode():
    """``explicit_none=True`` wins over a non-empty ``tool_categories`` --
    reserved entry for a future product UI for "zero tools"."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecNone

    spec = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"],  # would normally yield BY_CATEGORIES
        explicit_none=True,
    )
    assert isinstance(spec, _SpecNone)


def test_from_raw_name_allowlist_ignored_in_all_mode():
    """``name_allowlist`` is only meaningful in BY_CATEGORIES; silently
    ignored in ALL (full set already includes everything)."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecAll

    spec = ToolSelectionSpec.from_raw(
        tool_categories=None,
        name_allowlist={"some_worker_tool"},
    )
    # ALL mode: no name_allowlist field on _SpecAll, callsite that
    # asks for extras must have categories set.
    assert isinstance(spec, _SpecAll)


def test_from_raw_can_restrict_unconfigured_agent_to_workforce_extras_only():
    """Workforce manager runtime can opt out of legacy ALL semantics for
    unconfigured categories, yielding only injected worker names.
    """
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecByCategories

    spec = ToolSelectionSpec.from_raw(
        tool_categories=[],
        published_agent_ids=[42],  # dispatch: run the published-agent creator
        name_allowlist={"agent_42"},  # filter: keep this worker tool
        extras_only_when_unconfigured=True,
    )

    assert isinstance(spec, _SpecByCategories)
    assert spec.categories == frozenset()
    assert spec.name_allowlist == frozenset({"agent_42"})
    assert spec.includes_category("basic_tools") is False
    # Dispatch comes from published_agent_ids, not from the name allow-list.
    assert spec.includes_published_agent() is True
    assert spec.compute_allowed_names(
        [
            _mock_tool("exa_web_search", "basic_tools"),
            _mock_tool("agent_42", "agent"),
            _mock_tool("agent_99", "agent"),
        ]
    ) == frozenset({"agent_42"})


def test_from_raw_unconfigured_extras_only_without_extras_yields_none_mode():
    """A workforce manager with no configured categories and no worker
    extras should get zero tools, not all ordinary tools.
    """
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecNone

    spec = ToolSelectionSpec.from_raw(
        tool_categories=None,
        name_allowlist=set(),
        extras_only_when_unconfigured=True,
    )

    assert isinstance(spec, _SpecNone)


def test_name_allowlist_alone_does_not_trigger_published_dispatch():
    """``name_allowlist`` (incl. workforce extras) lands on the spec as a
    pure name-level filter; it MUST NOT by itself trigger the
    published-agent creator. Dispatch is declared via ``"agent"`` category
    or ``published_agent_ids`` (issue #539 -- filter vs dispatch are
    orthogonal)."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecByCategories

    spec = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"],
        name_allowlist={"worker_tool_a", "worker_tool_b"},
    )
    assert isinstance(spec, _SpecByCategories)
    assert spec.name_allowlist == frozenset({"worker_tool_a", "worker_tool_b"})
    # No "agent" category and no published_agent_ids -> creator stays off.
    assert spec.includes_published_agent() is False


# ----- Custom API creator dispatch ---------------------------------------


def test_by_categories_excludes_custom_api_when_other_missing():
    """P2 fix: ``categories={"basic_tools"}`` excludes ``"other"``, so Custom
    API tools cannot survive the post-build category filter. The
    ``create_db_custom_api_tools`` creator's ``get_custom_api_configs()``
    DB lookup is wasted I/O in this case -- ``includes_custom_api``
    must short-circuit."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecByCategories

    spec = _SpecByCategories(categories=frozenset({"basic_tools"}))
    assert spec.includes_custom_api() is False


def test_by_categories_excludes_custom_api_when_other_present():
    """Plain ``"other"`` must not bulk-enable every configured Custom API."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecByCategories

    spec = _SpecByCategories(categories=frozenset({"other"}))
    assert spec.includes_custom_api() is False


def test_by_categories_includes_custom_api_when_mcp_server_scoped():
    """A specific connector scope may load its matching Custom API wrapper."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecByCategories

    spec = _SpecByCategories(
        categories=frozenset(),
        mcp_servers=frozenset({"onedrive"}),
    )
    assert spec.includes_custom_api() is True


def test_from_raw_unconfigured_keeps_custom_api_by_default():
    """Legacy parity: a plain unconfigured spec (direct chat / no agent)
    still admits the Custom API creator unless the caller opts out."""
    spec = ToolSelectionSpec.from_raw(tool_categories=None)
    assert spec.is_all()
    assert spec.includes_custom_api() is True


def test_from_raw_unconfigured_can_exclude_custom_api():
    """Issue #798: a delegated workforce worker with NULL tool_categories
    must keep the legacy ALL-mode built-in tool set but NOT bulk-inherit
    every user-level Custom API it never selected."""
    spec = ToolSelectionSpec.from_raw(
        tool_categories=None,
        exclude_custom_api_when_unconfigured=True,
    )
    assert spec.is_all()
    assert spec.includes_custom_api() is False
    # Everything else keeps ALL-mode semantics: no name-level filter,
    # ordinary categories still admitted.
    assert spec.compute_allowed_names([]) is None
    assert spec.includes_category("basic_tools") is True


def test_exclude_custom_api_flag_is_noop_when_configured():
    """The opt-out only targets the unconfigured (NULL) legacy shape.
    Configured agents already scope Custom APIs to explicit
    ``mcp:<server>`` connectors; explicit ``[]`` stays NONE."""
    scoped = ToolSelectionSpec.from_raw(
        tool_categories=["mcp:onedrive"],
        exclude_custom_api_when_unconfigured=True,
    )
    assert scoped.is_by_categories()
    assert scoped.includes_custom_api() is True

    zero = ToolSelectionSpec.from_raw(
        tool_categories=[],
        exclude_custom_api_when_unconfigured=True,
    )
    assert zero.is_none()
    assert zero.includes_custom_api() is False


# ----- compute_allowed_names mode dispatch -------------------------------


def test_compute_allowed_names_all_returns_none():
    """ALL mode: factory should keep every tool, signalled by None."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecAll

    spec = _SpecAll()
    result = spec.compute_allowed_names(
        [_mock_tool("calc", "basic_tools"), _mock_tool("img", "image")]
    )
    assert result is None


def test_compute_allowed_names_none_returns_empty_frozenset():
    """NONE mode: factory should drop every tool, signalled by
    empty frozenset. Distinct from None (ALL) -- the
    ``if allowed_names is not None`` check in factory differentiates."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecNone

    spec = _SpecNone()
    result = spec.compute_allowed_names(
        [_mock_tool("calc", "basic_tools"), _mock_tool("img", "image")]
    )
    assert result == frozenset()


def test_compute_allowed_names_by_categories_filters_correctly():
    """BY_CATEGORIES mode: only tools whose category matches survive,
    plus any ``name_allowlist`` injection."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecByCategories

    spec = _SpecByCategories(
        categories=frozenset({"basic_tools"}),
        name_allowlist=frozenset({"injected_worker_tool"}),
    )
    result = spec.compute_allowed_names(
        [
            _mock_tool("calc", "basic_tools"),
            _mock_tool("img", "image"),  # not in categories
            _mock_tool("file", "file"),  # not in categories
        ]
    )
    assert result == frozenset({"calc", "injected_worker_tool"})


def test_compute_allowed_names_workforce_extra_does_not_admit_agent_category():
    """Injected workforce worker names must not broaden the user's category
    selection to every agent-category tool.
    """
    spec = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"],
        name_allowlist={"agent_42"},
    )
    result = spec.compute_allowed_names(
        [
            _mock_tool("calc", "basic_tools"),
            _mock_tool("agent_42", "agent"),
            _mock_tool("agent_99", "agent"),
        ]
    )

    assert spec.categories == frozenset({"basic_tools"})
    assert result == frozenset({"calc", "agent_42"})


# ----- Factory L252 dispatch through spec.compute_allowed_names ---------


async def test_factory_all_mode_keeps_all_tools(isolated_registry):
    """ALL mode: factory must NOT name-filter; all tools from the
    registry survive into the returned list."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecAll

    basic = AsyncMock(return_value=[_mock_tool("calc", "basic_tools")])
    basic.__name__ = "basic_creator"
    isolated_registry.register(basic, categories={"basic_tools"})

    cfg = MagicMock()
    cfg.get_tool_selection_spec.return_value = _SpecAll()
    cfg.get_allowed_tools.return_value = None
    cfg.get_sandbox.return_value = None
    cfg.get_workspace_config.return_value = None
    cfg.get_user_tool_overrides.return_value = {}
    # MagicMock auto-creates every attribute, so an unstubbed
    # get_user_tool_allowlist() would return a truthy mock that the factory's
    # positive-allowlist filter reads as "an allowlist containing no tools",
    # dropping every tool. None = "no allowlist configured" (no filtering).
    cfg.get_user_tool_allowlist.return_value = None
    cfg.get_max_output_length.return_value = None
    cfg.get_max_field_count.return_value = None
    cfg.get_max_recursion_depth.return_value = None

    tools = await ToolFactory.create_all_tools(cfg)
    assert [t.name for t in tools] == ["calc"]


async def test_factory_none_mode_filters_to_empty(isolated_registry):
    """NONE mode: factory must drop every tool (compute_allowed_names
    returns frozenset() → caller filters to [])."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecNone

    basic = AsyncMock(return_value=[_mock_tool("calc", "basic_tools")])
    basic.__name__ = "basic_creator"
    isolated_registry.register(basic, categories={"basic_tools"})

    cfg = MagicMock()
    cfg.get_tool_selection_spec.return_value = _SpecNone()
    cfg.get_allowed_tools.return_value = None
    cfg.get_sandbox.return_value = None
    cfg.get_workspace_config.return_value = None
    cfg.get_user_tool_overrides.return_value = {}
    # MagicMock auto-creates every attribute, so an unstubbed
    # get_user_tool_allowlist() would return a truthy mock that the factory's
    # positive-allowlist filter reads as "an allowlist containing no tools",
    # dropping every tool. None = "no allowlist configured" (no filtering).
    cfg.get_user_tool_allowlist.return_value = None
    cfg.get_max_output_length.return_value = None
    cfg.get_max_field_count.return_value = None
    cfg.get_max_recursion_depth.return_value = None

    tools = await ToolFactory.create_all_tools(cfg)
    assert tools == []


async def test_factory_by_categories_filters_by_compute_allowed_names(
    isolated_registry,
):
    """BY_CATEGORIES mode: factory must filter the registry's output to
    only the names returned by ``spec.compute_allowed_names``."""
    from xagent.core.tools.adapters.vibe.selection_spec import _SpecByCategories

    basic_creator = AsyncMock(
        return_value=[
            _mock_tool("calc", "basic_tools"),
            _mock_tool("search", "basic_tools"),
        ]
    )
    basic_creator.__name__ = "basic_creator"
    file_creator = AsyncMock(return_value=[_mock_tool("read", "file")])
    file_creator.__name__ = "file_creator"
    isolated_registry.register(basic_creator, categories={"basic_tools"})
    isolated_registry.register(file_creator, categories={"file"})

    cfg = MagicMock()
    cfg.get_tool_selection_spec.return_value = _SpecByCategories(
        categories=frozenset({"basic_tools"})
    )
    cfg.get_allowed_tools.return_value = None
    cfg.get_sandbox.return_value = None
    cfg.get_workspace_config.return_value = None
    cfg.get_user_tool_overrides.return_value = {}
    # MagicMock auto-creates every attribute, so an unstubbed
    # get_user_tool_allowlist() would return a truthy mock that the factory's
    # positive-allowlist filter reads as "an allowlist containing no tools",
    # dropping every tool. None = "no allowlist configured" (no filtering).
    cfg.get_user_tool_allowlist.return_value = None
    cfg.get_max_output_length.return_value = None
    cfg.get_max_field_count.return_value = None
    cfg.get_max_recursion_depth.return_value = None

    tools = await ToolFactory.create_all_tools(cfg)
    # ``file_creator`` is registry-skipped (declared "file", spec wants
    # only "basic_tools"); ``basic_creator`` runs and both names survive
    # the post-build filter.
    assert sorted(t.name for t in tools) == ["calc", "search"]


def test_compute_allowed_names_by_categories_mcp_subcategory_match():
    """``mcp:Gmail`` scope matches tools whose ``source_server`` is
    ``gmail`` (normalized at generation)."""
    # Use from_raw so ``mcp_servers`` is derived consistently with
    # ``categories`` -- direct ``_SpecByCategories`` construction with
    # ``mcp:<server>`` in categories but ``mcp_servers=None`` is
    # rejected by ``__post_init__`` (defense against bypass).
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp:Gmail"])
    result = spec.compute_allowed_names(
        [
            _mock_tool("mcp_gmail_send", "mcp", source_server="gmail"),
            _mock_tool("mcp_gmail_read", "mcp", source_server="gmail"),
            # different server
            _mock_tool("mcp_slack_post", "mcp", source_server="slack"),
            _mock_tool("calc", "basic_tools"),
        ]
    )
    assert result == frozenset({"mcp_gmail_send", "mcp_gmail_read"})


# ----- Mechanical SSOT pins(防未来同类回归)-----------------------------
#
# Defense-in-depth source-level grep tests. ABC + abstractmethod already
# polices mode-dispatch completeness; these tests catch the kind of
# pattern that the SSOT extraction was meant to eliminate — new
# callpaths that bypass the normalizer with inline category matching,
# new ``@register_tool`` creators forgetting the ``categories=``
# annotation. If one fails, the message points the reader at the fix;
# do NOT silence the test, fix the violation.

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src"


def _iter_production_python_files():
    """Yield every .py under src/ EXCEPT the helper module(s) that
    legitimately implement the inlined match logic. Tests live under
    tests/ so we skip src/ → tests/ is naturally excluded."""
    helper_modules = {"selection_spec.py"}
    for path in _SRC_ROOT.rglob("*.py"):
        if path.name in helper_modules:
            continue
        yield path


def test_no_inline_tool_categories_matching_in_production():
    """Mechanical SSOT pin: only ``selection_spec.py`` may iterate
    ``all_tools`` and match against ``tool.metadata.category`` to
    derive a name allow-list. Any other file doing this bypasses the
    ``empty list = ALL`` invariant — the exact failure mode the
    ``AgentTool`` delegation path previously had.

    If you legitimately need this mapping in a new file, call
    ``ToolSelectionSpec.from_raw(...)`` and let
    ``spec.compute_allowed_names`` do the matching instead.
    """
    inline_pattern = re.compile(
        r"for\s+\w+\s+in\s+all_tools.*?metadata\.category", re.DOTALL
    )
    offenders: list[str] = []
    for path in _iter_production_python_files():
        try:
            content = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if inline_pattern.search(content):
            offenders.append(str(path.relative_to(_REPO_ROOT)))
    assert not offenders, (
        f"Inline ``for tool in all_tools: ...metadata.category`` found in "
        f"{offenders}. This bypasses the ToolSelectionSpec SSOT and risks "
        f"the P1 regression where ``Agent.tool_categories=[]`` bypasses "
        f"``_SpecNone`` zero-tool enforcement. Replace with "
        f"``ToolSelectionSpec.from_raw(tool_categories=...)`` and let "
        f"``spec.compute_allowed_names`` do the matching."
    )


def test_register_tool_must_declare_categories_or_be_allowlisted():
    """Every ``@register_tool`` creator MUST declare ``categories=``
    (so the registry can skip it on category mismatch) OR be in the
    explicit allowlist below. ``create_db_custom_api_tools`` is the
    one legitimate unannotated creator because its tools have a
    dynamic category that the spec's ``includes_custom_api`` checks
    at runtime (the P2 fix). Any NEW unannotated creator must be
    added here with rationale -- silently adding one risks the same
    P2 perf-leak pattern (running the creator's DB lookup when the
    spec would have skipped a static creator)."""
    unannotated_allowlist = {"create_db_custom_api_tools"}
    bare_register_pattern = re.compile(
        r"^@register_tool\s*$",  # @register_tool with no args
        re.MULTILINE,
    )
    function_def_after = re.compile(
        r"^@register_tool\s*\n(?:async\s+)?def\s+(\w+)\b", re.MULTILINE
    )
    offenders: list[str] = []
    for path in _iter_production_python_files():
        try:
            content = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if not bare_register_pattern.search(content):
            continue
        # File has a bare ``@register_tool``; find the function name(s)
        for match in function_def_after.finditer(content):
            func_name = match.group(1)
            if func_name not in unannotated_allowlist:
                offenders.append(f"{path.relative_to(_REPO_ROOT)}:{func_name}")
    assert not offenders, (
        f"Unannotated ``@register_tool`` creators found: {offenders}. "
        f"Every creator MUST declare its categories statically "
        f"(``@register_tool(categories={{'basic_tools'}})``) so the registry "
        f"can skip it without invoking the creator (and any DB / network "
        f"I/O the creator does). The only legitimate exception is "
        f"``create_db_custom_api_tools`` whose tools have dynamic "
        f"categories — the spec's ``includes_custom_api`` checks that at "
        f"runtime. If you have a new dynamic-category creator, add it to "
        f"the allowlist with rationale AND make sure "
        f"``ToolSelectionSpec`` has the corresponding ``includes_*`` "
        f"short-circuit method."
    )


# ----- Follow-up review regressions(防回归)-----------------------------


def test_factory_falls_back_to_get_allowed_tools_when_spec_none():
    """When the caller doesn't supply a ``ToolSelectionSpec``,
    ``BaseToolConfig.get_allowed_tools()`` is still the public
    name-allow-list contract (standalone ``ToolConfig`` callers).
    Factory must honour the raw list rather than silently keeping
    every tool.
    """
    import asyncio
    from unittest.mock import MagicMock as _MagicMock

    tool_allowed = _mock_tool("allowed", "basic_tools")
    tool_leaked = _mock_tool("leaked", "basic_tools")

    cfg = _MagicMock()
    cfg.get_tool_selection_spec.return_value = None
    cfg.get_allowed_tools.return_value = ["allowed"]
    cfg.get_sandbox.return_value = None
    cfg.get_workspace_config.return_value = None
    cfg.get_user_tool_overrides.return_value = {}
    # MagicMock auto-creates every attribute, so an unstubbed
    # get_user_tool_allowlist() would return a truthy mock that the factory's
    # positive-allowlist filter reads as "an allowlist containing no tools",
    # dropping every tool. None = "no allowlist configured" (no filtering).
    cfg.get_user_tool_allowlist.return_value = None
    cfg.get_max_output_length.return_value = None
    cfg.get_max_field_count.return_value = None
    cfg.get_max_recursion_depth.return_value = None

    saved_creators = list(ToolRegistry._tool_creators)
    saved_imported = ToolRegistry._modules_imported
    ToolRegistry._tool_creators = []
    ToolRegistry._modules_imported = True
    try:

        async def creator(_cfg):
            return [tool_allowed, tool_leaked]

        creator.__name__ = "test_creator"
        ToolRegistry.register(creator, categories={"basic_tools"})

        tools = asyncio.run(ToolFactory.create_all_tools(cfg))
        assert [t.name for t in tools] == ["allowed"], (
            "spec=None must still apply config.get_allowed_tools() as a "
            "name allow-list; leaving every tool through breaks the "
            "legacy ToolConfig contract."
        )
    finally:
        ToolRegistry._tool_creators = saved_creators
        ToolRegistry._modules_imported = saved_imported


def test_factory_prefers_spec_and_warns_when_allowed_tools_also_set(caplog):
    """When BOTH a spec and a legacy allowed_tools list are supplied, the
    factory prefers the spec (ignores the legacy list) and logs a warning
    rather than silently intersecting (issue #539)."""
    import asyncio
    import logging
    from unittest.mock import MagicMock as _MagicMock

    tool_a = _mock_tool("a", "basic_tools")
    tool_b = _mock_tool("b", "basic_tools")

    cfg = _MagicMock()
    cfg.get_tool_selection_spec.return_value = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"]
    )
    cfg.get_allowed_tools.return_value = ["a"]  # stale legacy list
    cfg.get_sandbox.return_value = None
    cfg.get_workspace_config.return_value = None
    cfg.get_user_tool_overrides.return_value = {}
    # MagicMock auto-creates every attribute, so an unstubbed
    # get_user_tool_allowlist() would return a truthy mock that the factory's
    # positive-allowlist filter reads as "an allowlist containing no tools",
    # dropping every tool. None = "no allowlist configured" (no filtering).
    cfg.get_user_tool_allowlist.return_value = None
    cfg.get_max_output_length.return_value = None
    cfg.get_max_field_count.return_value = None
    cfg.get_max_recursion_depth.return_value = None

    saved_creators = list(ToolRegistry._tool_creators)
    saved_imported = ToolRegistry._modules_imported
    ToolRegistry._tool_creators = []
    ToolRegistry._modules_imported = True
    try:

        async def creator(_cfg):
            return [tool_a, tool_b]

        creator.__name__ = "test_creator"
        ToolRegistry.register(creator, categories={"basic_tools"})

        with caplog.at_level(logging.WARNING):
            tools = asyncio.run(ToolFactory.create_all_tools(cfg))

        # Spec wins: "basic_tools" admits both; the legacy ["a"] is ignored.
        assert {t.name for t in tools} == {"a", "b"}
        assert any("legacy allowed_tools" in r.getMessage() for r in caplog.records)
    finally:
        ToolRegistry._tool_creators = saved_creators
        ToolRegistry._modules_imported = saved_imported


def test_compute_allowed_names_plain_mcp_admits_all_mcp_tools():
    """User picked plain ``["mcp"]`` (no server qualifier) — MUST
    admit every mcp-category tool, not 0. Previously broken because
    the name-filter step routed all mcp/other tools to sub-category
    matching, which found no ``mcp:<server>`` entry to match against."""
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp"])
    result = spec.compute_allowed_names(
        [
            _mock_tool("mcp_gmail_send", "mcp"),
            _mock_tool("mcp_slack_post", "mcp"),
            _mock_tool("calc", "basic_tools"),
        ]
    )
    assert result == frozenset({"mcp_gmail_send", "mcp_slack_post"})


def test_compute_allowed_names_plain_other_is_ignored():
    """Plain ``other`` is not an assignable agent capability."""
    spec = ToolSelectionSpec.from_raw(tool_categories=["other"])
    result = spec.compute_allowed_names(
        [
            _mock_tool("api_custom_call", "other"),
            _mock_tool("api_legacy_call", "other"),
            _mock_tool("calc", "basic_tools"),
        ]
    )
    assert result == frozenset()


def test_from_raw_warns_when_dropping_other(caplog):
    """A legacy ``["other"]``-only agent silently loses Custom API
    access (see module docstring / PR #716 review thread) -- warn so
    it is traceable instead of a silent behavior change. Covers both
    the degraded (zero-tools) case and a mixed case where the agent
    keeps its other categories, so the warning is proven to fire in
    both -- not just whichever one happens to trip the assertion."""
    with caplog.at_level("WARNING"):
        spec = ToolSelectionSpec.from_raw(tool_categories=["other"])
    assert spec.is_none()
    assert any(repr(["other"]) in record.getMessage() for record in caplog.records)

    caplog.clear()
    with caplog.at_level("WARNING"):
        spec = ToolSelectionSpec.from_raw(tool_categories=["basic_tools", "other"])
    assert spec.categories == frozenset({"basic_tools"})
    assert any(
        repr(["basic_tools", "other"]) in record.getMessage()
        for record in caplog.records
    )


def test_compute_allowed_names_mcp_server_does_not_broaden_to_all_mcp():
    """User picked only ``["mcp:Gmail"]`` — MUST stay narrow to
    Gmail's mcp tools, NOT broaden to every mcp tool."""
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp:Gmail"])
    result = spec.compute_allowed_names(
        [
            _mock_tool("mcp_gmail_send", "mcp", source_server="gmail"),
            _mock_tool("mcp_slack_post", "mcp", source_server="slack"),
        ]
    )
    assert result == frozenset({"mcp_gmail_send"})


def test_compute_allowed_names_mixed_plain_and_server_picks():
    """``other`` is ignored even when mixed with a scoped connector."""
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp:Gmail", "other"])
    result = spec.compute_allowed_names(
        [
            _mock_tool("mcp_gmail_send", "mcp", source_server="gmail"),
            _mock_tool("mcp_slack_post", "mcp", source_server="slack"),
            _mock_tool("api_custom_call", "other", source_server="custom"),
            _mock_tool("calc", "basic_tools"),
        ]
    )
    assert result == frozenset({"mcp_gmail_send"})


def test_compute_allowed_names_plain_mcp_wins_over_server_scope():
    """``["mcp", "mcp:Gmail"]`` — the plain "mcp" category admits ALL mcp
    tools; the parallel server scope does not narrow it (plain wins)."""
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp", "mcp:Gmail"])
    assert "mcp" in spec.categories
    assert spec.mcp_servers == frozenset({"gmail"})
    result = spec.compute_allowed_names(
        [
            _mock_tool("mcp_gmail_send", "mcp"),
            _mock_tool("mcp_slack_post", "mcp"),
            _mock_tool("calc", "basic_tools"),
        ]
    )
    assert result == frozenset({"mcp_gmail_send", "mcp_slack_post"})


def test_from_raw_generic_name_allowlist_unions_into_results():
    """The generic ``name_allowlist`` param (not only workforce extras)
    lands on the spec and is unioned into compute_allowed_names alongside
    the category matches."""
    spec = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"],
        name_allowlist={"foo_tool"},
    )
    assert spec.name_allowlist == frozenset({"foo_tool"})
    result = spec.compute_allowed_names(
        [
            _mock_tool("calc", "basic_tools"),
            _mock_tool("img", "image"),
            _mock_tool("foo_tool", "other"),
        ]
    )
    assert result == frozenset({"calc", "foo_tool"})


def test_spec_wants_mcp_only_for_explicit_mcp_selection():
    """MCP config loading must only run for explicit MCP selections."""
    from xagent.core.tools.adapters.vibe.selection_spec import (
        _SpecAll,
        _SpecNone,
        should_load_mcp_server_configs,
    )
    from xagent.web.services.agent_service_manager import _spec_wants_mcp

    specs = [
        (None, False),
        (_SpecAll(), False),
        (_SpecNone(), False),
        (ToolSelectionSpec.from_raw(tool_categories=[]), False),
        (ToolSelectionSpec.from_raw(tool_categories=None), False),
        (ToolSelectionSpec.from_raw(tool_categories=["basic_tools"]), False),
        (ToolSelectionSpec.from_raw(tool_categories=["mcp"]), True),
        (ToolSelectionSpec.from_raw(tool_categories=["mcp:Gmail"]), True),
        (
            ToolSelectionSpec.from_raw(tool_categories=["basic_tools", "mcp:Gmail"]),
            True,
        ),
    ]

    for spec, expected in specs:
        assert should_load_mcp_server_configs(spec) is expected
        assert _spec_wants_mcp(spec) is expected


def test_ssh_tools_survive_a_selection_that_never_names_ssh() -> None:
    """``ssh`` is never selectable in the builder's category picker (the
    tool-list endpoint cannot enumerate SSH tools), so filtering on it would
    leave every configured agent without the tools its binding grants."""
    result = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"]
    ).compute_allowed_names(
        [
            _mock_tool("calculator", "basic_tools"),
            _mock_tool("ssh_execute", "ssh"),
            _mock_tool("file_read", "file"),
        ],
    )
    assert sorted(result or []) == ["calculator", "ssh_execute"]


def test_connector_only_selection_still_gets_its_ssh_tools() -> None:
    """A ``mcp:<server>``-only selection lands in ``mcp_servers`` with empty
    ``categories`` -- still a user opt-in, so the binding rides along."""
    spec = ToolSelectionSpec.from_raw(tool_categories=["mcp:gmail"])
    assert spec.categories == frozenset() and spec.mcp_servers == frozenset({"gmail"})

    result = spec.compute_allowed_names(
        [
            _mock_tool("mcp_gmail_send", "mcp", source_server="gmail"),
            _mock_tool("ssh_execute", "ssh"),
        ],
    )
    assert result == frozenset({"mcp_gmail_send", "ssh_execute"})
    assert ToolRegistry._should_run_creator(frozenset({"ssh"}), spec, None) is True


def test_unconfigured_workforce_manager_stays_worker_tools_only() -> None:
    """The binding rides along a real category selection only.

    An unconfigured workforce manager is BY_CATEGORIES with EMPTY categories
    plus a worker-tool ``name_allowlist`` -- an internal injection, not a user
    opt-in -- so it must keep the worker-tools-only invariant even when the
    manager agent itself carries an SSH binding.
    """
    spec = ToolSelectionSpec.from_raw(
        tool_categories=None,
        published_agent_ids=[7],
        name_allowlist={"ask_agent_worker1"},
        extras_only_when_unconfigured=True,
    )
    assert spec.is_by_categories() and spec.categories == frozenset()

    result = spec.compute_allowed_names(
        [_mock_tool("ask_agent_worker1", "agent"), _mock_tool("ssh_execute", "ssh")],
    )
    assert result == frozenset({"ask_agent_worker1"})
    assert ToolRegistry._should_run_creator(frozenset({"ssh"}), spec, None) is False, (
        "an injection-only spec must not dispatch the SSH creator either"
    )


def test_should_run_creator_runs_ssh_for_any_configured_selection() -> None:
    """The SSH creator gates on the target binding itself, so a selection that
    never names ``ssh`` must still dispatch it -- zero-tools must not."""
    declared = frozenset({"ssh"})
    basic_only = ToolSelectionSpec.from_raw(tool_categories=["basic_tools"])
    assert ToolRegistry._should_run_creator(declared, basic_only, None) is True
    zero_tools = ToolSelectionSpec.from_raw(tool_categories=[])
    assert ToolRegistry._should_run_creator(declared, zero_tools, None) is False

    # A creator declaring ssh alongside an unselected category still runs, and
    # the name filter -- not this gate -- drops its non-ssh tools.
    mixed = frozenset({"ssh", "browser"})
    assert ToolRegistry._should_run_creator(mixed, basic_only, None) is True
    assert basic_only.compute_allowed_names(
        [_mock_tool("ssh_execute", "ssh"), _mock_tool("browser_open", "browser")],
    ) == frozenset({"ssh_execute"})


def test_selecting_ssh_explicitly_matches_omitting_it() -> None:
    """``ssh`` is not selectable in the picker, so the binding -- not the
    category list -- is the authority: an agent with a binding gets the same
    tools whether the saved list names ``ssh`` or not. Removing it from an
    already-saved list is therefore a no-op today; a real opt-out means
    dropping the binding (or its own switch, out of scope here).
    """
    tools = [_mock_tool("calculator", "basic_tools"), _mock_tool("ssh_execute", "ssh")]
    with_ssh = ToolSelectionSpec.from_raw(tool_categories=["basic_tools", "ssh"])
    without_ssh = ToolSelectionSpec.from_raw(tool_categories=["basic_tools"])

    assert with_ssh.compute_allowed_names(tools) == without_ssh.compute_allowed_names(
        tools
    )
    declared = frozenset({"ssh"})
    assert ToolRegistry._should_run_creator(
        declared, with_ssh, None
    ) is ToolRegistry._should_run_creator(declared, without_ssh, None)


def test_published_agent_scope_alone_is_not_an_injection() -> None:
    """Only the injection-only shape (worker tool names, nothing selectable)
    is denied -- a spec scoped by ``published_agent_ids`` alone is not it."""
    spec = ToolSelectionSpec.from_raw(
        tool_categories=None,
        published_agent_ids=[7],
        extras_only_when_unconfigured=True,
    )
    assert spec.is_by_categories() and spec.includes_binding_authorized()


def test_includes_category_agrees_with_the_other_two_gates_on_ssh() -> None:
    """Third gate parity: a future caller asking ``includes_category("ssh")``
    must get the same answer the dispatch and name filters give."""
    assert ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"]
    ).includes_category("ssh")
    assert not ToolSelectionSpec.from_raw(tool_categories=[]).includes_category("ssh")


# ----- A caller withholding a binding-authorized category for one call ------


def test_excluded_binding_authorized_category_withholds_ssh() -> None:
    """``ssh`` rides along because a binding grants it, never because the list
    names it -- so the exclusion set, not the category list, is what can
    withhold it for one call. All three gates must agree, and the same input
    without the exclusion must keep the binding's tools."""
    tools = [_mock_tool("calculator", "basic_tools"), _mock_tool("ssh_execute", "ssh")]
    spec = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"],
        excluded_binding_authorized=frozenset({"ssh"}),
    )
    assert spec.is_by_categories()
    assert spec.excluded_binding_authorized == frozenset({"ssh"})
    assert spec.includes_binding_authorized() is False
    assert spec.includes_category("ssh") is False
    assert spec.compute_allowed_names(tools) == frozenset({"calculator"})
    assert ToolRegistry._should_run_creator(frozenset({"ssh"}), spec, None) is False

    # Negative control: nothing excluded, the binding's tools stay.
    unexcluded = ToolSelectionSpec.from_raw(tool_categories=["basic_tools"])
    assert unexcluded.excluded_binding_authorized == frozenset()
    assert unexcluded.includes_binding_authorized() is True
    assert unexcluded.includes_category("ssh") is True
    assert unexcluded.compute_allowed_names(tools) == frozenset(
        {"calculator", "ssh_execute"}
    )
    assert (
        ToolRegistry._should_run_creator(frozenset({"ssh"}), unexcluded, None) is True
    )


def test_excluded_binding_authorized_ignores_categories_a_binding_cannot_grant():
    """Only ``BINDING_AUTHORIZED_CATEGORIES`` members are read from the set:
    an ordinary category there changes nothing, because the category list --
    not this channel -- is what selects those."""
    spec = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"],
        excluded_binding_authorized=frozenset({"web_tools", "file", "mcp"}),
    )
    assert spec.includes_binding_authorized() is True
    assert spec.includes_category("ssh") is True
    assert spec.compute_allowed_names(
        [_mock_tool("calculator", "basic_tools"), _mock_tool("ssh_execute", "ssh")]
    ) == frozenset({"calculator", "ssh_execute"})


def test_excluded_binding_authorized_survives_the_actor_selection_rewrites() -> None:
    """Both post-normalization rewrites rebuild the spec with ``replace``: an
    actor-marked task or a delegated worker must not regain the withheld
    tools through either."""
    from xagent.core.tools.adapters.vibe.selection_spec import (
        with_mcp_tools,
        without_published_agent_tools,
    )

    spec = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools", "agent"],
        published_agent_ids=[7],
        excluded_binding_authorized=frozenset({"ssh"}),
    )
    for rewritten in (with_mcp_tools(spec), without_published_agent_tools(spec)):
        assert rewritten.includes_binding_authorized() is False, rewritten
        assert rewritten.includes_category("ssh") is False


def test_excluded_binding_authorized_leaves_all_and_none_modes_alone() -> None:
    """ALL / NONE answer ``includes_binding_authorized`` from their mode;
    only BY_CATEGORIES carries the set (an exclusion is not expressible
    without an explicit category list either)."""
    all_spec = ToolSelectionSpec.from_raw(
        tool_categories=None,
        excluded_binding_authorized=frozenset({"ssh"}),
    )
    assert all_spec.is_all()
    assert all_spec.includes_binding_authorized() is True

    none_spec = ToolSelectionSpec.from_raw(
        tool_categories=[],
        excluded_binding_authorized=frozenset({"ssh"}),
    )
    assert none_spec.is_none()
    assert none_spec.includes_binding_authorized() is False


async def test_registry_skips_the_ssh_creator_when_the_call_excludes_it(
    isolated_registry,
) -> None:
    """The dispatch gate, not just the name filter: a caller withholding
    ``ssh`` must not pay for the creator's binding lookup at all."""
    ssh_creator = AsyncMock(return_value=[_mock_tool("ssh_execute", "ssh")])
    ssh_creator.__name__ = "create_ssh_tools"
    basic = AsyncMock(return_value=[_mock_tool("calculator", "basic_tools")])
    basic.__name__ = "basic_creator"
    isolated_registry.register(ssh_creator, categories={"ssh"})
    isolated_registry.register(basic, categories={"basic_tools"})

    excluded = ToolSelectionSpec.from_raw(
        tool_categories=["basic_tools"],
        excluded_binding_authorized=frozenset({"ssh"}),
    )
    tools = await isolated_registry.create_registered_tools(_FakeConfig(excluded))

    assert ssh_creator.await_count == 0
    assert [tool.name for tool in tools] == ["calculator"]

    # Negative control: the same registration without the exclusion runs it.
    unexcluded = ToolSelectionSpec.from_raw(tool_categories=["basic_tools"])
    tools = await isolated_registry.create_registered_tools(_FakeConfig(unexcluded))

    assert ssh_creator.await_count == 1
    assert sorted(tool.name for tool in tools) == ["calculator", "ssh_execute"]
