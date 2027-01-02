from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.tools.adapters.vibe.factory import ToolRegistry
from xagent.core.tools.adapters.vibe.mcp_tools import create_mcp_tools
from xagent.core.tools.adapters.vibe.selection_spec import (
    ToolSelectionSpec,
    without_published_agent_tools,
)
from xagent.web.models.task import TaskStatus
from xagent.web.services.agent_service_manager import (
    AgentServiceManager,
    _build_tool_selection_spec_for_task,
    _spec_wants_mcp,
)
from xagent.web.services.channel_runtime import ChannelTaskMode
from xagent.web.services.mcp_runtime import (
    MCPBuiltinOAuthActorPolicy,
    MCPBuiltinOAuthActorPolicyMismatchError,
    MCPBuiltinOAuthActorPolicyRequiredError,
)
from xagent.web.services.task_runtime import (
    MCP_RUNTIME_AUTHORIZATION_POLICY_REQUIRED_KEY,
)
from xagent.web.services.task_setup_snapshot import (
    RuntimeUserFields,
    TaskModelOverride,
    TaskReconstructionSnapshot,
    TaskSetupSnapshot,
    _TaskFields,
    apply_task_model_override,
)


def _snapshot(
    *,
    marker: Any = True,
    status: TaskStatus = TaskStatus.PENDING,
    has_reconstructable_history: bool = False,
    agent_config: dict[str, Any] | None = None,
    task_agent_id: int | None = None,
    task_agent_config: dict[str, Any] | None = None,
    runtime_agent: Any = None,
    task_llm: Any = None,
    run_id: str | None = None,
) -> TaskSetupSnapshot:
    return TaskSetupSnapshot(
        task=_TaskFields(
            id=42,
            user_id=1,
            status=status,
            source="external",
            agent_id=task_agent_id,
            agent_config=(
                task_agent_config
                if task_agent_config is not None
                else {
                    MCP_RUNTIME_AUTHORIZATION_POLICY_REQUIRED_KEY: marker,
                    **(
                        {"mcp_runtime_authorization_policy_identity": "actor:alice"}
                        if marker is True
                        else {}
                    ),
                }
            ),
            model_name=None,
            compact_model_name=None,
            execution_mode="flash",
            agent_type="standard",
            run_id=run_id,
        ),
        runtime_user=RuntimeUserFields(id=1, is_admin=False),
        has_reconstructable_history=has_reconstructable_history,
        task_pattern="single_call",
        task_llm=task_llm,
        task_fast_llm=None,
        task_vision_llm=None,
        task_compact_llm=None,
        agent=runtime_agent,
        agent_config=agent_config,
        excluded_agent_id=None,
        reconstruction=TaskReconstructionSnapshot(
            tracer_events=(
                (
                    {
                        "id": "actor-event",
                        "event_type": "agent_step",
                        "task_id": "42",
                        "step_id": None,
                        "timestamp": None,
                        "data": {},
                        "parent_id": None,
                    },
                )
                if has_reconstructable_history
                else ()
            ),
            has_history=has_reconstructable_history,
        ),
    )


class _Agent:
    def __init__(self, tool_config: Any) -> None:
        self.tool_config = tool_config
        self.workspace = None
        self.invalidate_tools = MagicMock()

    def set_conversation_history(
        self,
        _messages: list[dict[str, Any]],
        *,
        watermark: int | None = None,
        event_watermark: dict[str, Any] | None = None,
    ) -> None: ...

    def set_execution_context_messages(self, _messages: list[Any]) -> None: ...

    def set_recovered_skill_context(self, _context: Any) -> None: ...

    async def reconstruct_from_history(self, *_args: Any) -> None: ...

    def cleanup_workspace(self) -> None: ...


@pytest.fixture
def actor_policy() -> MCPBuiltinOAuthActorPolicy:
    return MCPBuiltinOAuthActorPolicy(resource_owner_key="actor:alice")


@pytest.mark.asyncio
async def test_marked_task_requires_policy_before_tool_construction() -> None:
    manager = AgentServiceManager()
    create_tools = AsyncMock()

    with (
        patch(
            "xagent.web.services.agent_service_manager.create_default_tools",
            new=create_tools,
        ),
        patch("xagent.web.sandbox_manager.get_sandbox_manager", return_value=None),
        pytest.raises(
            MCPBuiltinOAuthActorPolicyRequiredError,
            match="requires an MCP runtime authorization policy",
        ),
    ):
        await manager.get_agent_for_task(
            42,
            task_setup_snapshot=_snapshot(),
            task_owner_user_id=1,
            resolved_execution_scope=None,
        )

    create_tools.assert_not_awaited()


@pytest.mark.asyncio
async def test_marked_task_binds_policy_and_omits_published_agent_tools(
    actor_policy: MCPBuiltinOAuthActorPolicy,
) -> None:
    manager = AgentServiceManager()
    tool_config = MagicMock()
    tool_config.set_execution_scope.return_value = False
    create_tools = AsyncMock(return_value=([], tool_config))
    agent = _Agent(tool_config)

    with (
        patch(
            "xagent.web.services.agent_service_manager.create_default_tools",
            new=create_tools,
        ),
        patch(
            "xagent.web.services.agent_service_manager.create_task_tracer",
            return_value=MagicMock(),
        ),
        patch("xagent.web.sandbox_manager.get_sandbox_manager", return_value=None),
        patch(
            "xagent.web.services.agent_service_manager.AgentService", return_value=agent
        ),
    ):
        built = await manager.get_agent_for_task(
            42,
            task_setup_snapshot=_snapshot(
                agent_config={
                    "knowledge_bases": [],
                    "skills": [],
                    "tool_categories": ["web_search", "file"],
                }
            ),
            task_owner_user_id=1,
            mcp_runtime_authorization_policy=actor_policy,
            resolved_execution_scope=None,
        )

    assert built is agent
    kwargs = create_tools.await_args.kwargs
    assert kwargs["mcp_runtime_authorization_policy"] is actor_policy
    assert _spec_wants_mcp(kwargs["tool_selection_spec"])
    assert not kwargs["tool_selection_spec"].includes_published_agent()
    assert manager._mcp_actor_policies[42] is actor_policy


@pytest.mark.asyncio
async def test_actor_interaction_rejects_different_persisted_policy(
    actor_policy: MCPBuiltinOAuthActorPolicy,
) -> None:
    manager = AgentServiceManager()
    create_tools = AsyncMock()

    with (
        patch(
            "xagent.web.services.agent_service_manager.create_default_tools",
            new=create_tools,
        ),
        pytest.raises(
            MCPBuiltinOAuthActorPolicyMismatchError,
            match="durable identity",
        ),
    ):
        await manager.get_agent_for_task(
            42,
            task_setup_snapshot=_snapshot(
                status=TaskStatus.RUNNING,
                has_reconstructable_history=True,
                task_agent_id=7,
                runtime_agent=MagicMock(id=7),
                task_agent_config={
                    MCP_RUNTIME_AUTHORIZATION_POLICY_REQUIRED_KEY: True,
                    "mcp_runtime_authorization_policy_identity": "actor:bob",
                },
            ),
            task_owner_user_id=1,
            mcp_runtime_authorization_policy=actor_policy,
            task_mode=ChannelTaskMode.ACTOR_INTERACTION,
            resolved_execution_scope=None,
        )

    create_tools.assert_not_awaited()


@pytest.mark.asyncio
async def test_actor_interaction_rejects_deleted_claimed_agent(
    actor_policy: MCPBuiltinOAuthActorPolicy,
) -> None:
    manager = AgentServiceManager()
    create_tools = AsyncMock()

    with (
        patch(
            "xagent.web.services.agent_service_manager.create_default_tools",
            new=create_tools,
        ),
        pytest.raises(
            MCPBuiltinOAuthActorPolicyRequiredError,
            match="claimed agent is unavailable",
        ),
    ):
        await manager.get_agent_for_task(
            42,
            task_setup_snapshot=_snapshot(
                status=TaskStatus.RUNNING,
                has_reconstructable_history=True,
                task_agent_id=7,
                runtime_agent=None,
            ),
            task_owner_user_id=1,
            mcp_runtime_authorization_policy=actor_policy,
            task_mode=ChannelTaskMode.ACTOR_INTERACTION,
            resolved_execution_scope=None,
        )

    create_tools.assert_not_awaited()


@pytest.mark.asyncio
async def test_published_agent_factory_is_never_reached_for_actor_selection() -> None:
    published_factory = AsyncMock(return_value=[])
    ordinary_factory = AsyncMock(return_value=[])
    spec = without_published_agent_tools(
        ToolSelectionSpec.from_raw(tool_categories=None)
    )
    config = MagicMock()
    config.get_tool_selection_spec.return_value = spec

    with (
        patch.object(ToolRegistry, "_import_tool_modules"),
        patch.object(
            ToolRegistry,
            "_tool_creators",
            [
                (published_factory, frozenset({"agent"}), "published_agent"),
                (ordinary_factory, frozenset({"basic"}), None),
            ],
        ),
    ):
        assert await ToolRegistry.create_registered_tools(config) == []

    published_factory.assert_not_awaited()
    ordinary_factory.assert_awaited_once_with(config)


@pytest.mark.asyncio
async def test_marked_warm_reuse_without_policy_and_policy_mismatch_fail_closed(
    actor_policy: MCPBuiltinOAuthActorPolicy,
) -> None:
    manager = AgentServiceManager()
    cached = MagicMock()
    manager._agents[42] = cached
    manager._agent_owner_ids[42] = 1
    manager._agent_scope_fingerprints[42] = None
    manager._mcp_actor_policies[42] = actor_policy

    with pytest.raises(MCPBuiltinOAuthActorPolicyRequiredError):
        await manager.get_agent_for_task(
            42,
            task_owner_user_id=1,
            resolved_execution_scope=None,
        )

    different_policy = MCPBuiltinOAuthActorPolicy(resource_owner_key="actor:bob")
    with pytest.raises(MCPBuiltinOAuthActorPolicyMismatchError):
        await manager.get_agent_for_task(
            42,
            task_owner_user_id=1,
            mcp_runtime_authorization_policy=different_policy,
            resolved_execution_scope=None,
        )

    assert manager._agents[42] is cached
    cached.invalidate_tools.assert_not_called()


@pytest.mark.asyncio
async def test_marked_task_reconstruction_is_rejected_even_with_policy(
    actor_policy: MCPBuiltinOAuthActorPolicy,
) -> None:
    manager = AgentServiceManager()
    reconstruct = AsyncMock()

    with (
        patch.object(manager, "_reconstruct_agent_from_history", new=reconstruct),
        pytest.raises(MCPBuiltinOAuthActorPolicyRequiredError, match="reconstruction"),
    ):
        await manager.get_agent_for_task(
            42,
            task_setup_snapshot=_snapshot(
                status=TaskStatus.PAUSED,
                has_reconstructable_history=True,
            ),
            task_owner_user_id=1,
            mcp_runtime_authorization_policy=actor_policy,
            resolved_execution_scope=None,
        )

    reconstruct.assert_not_awaited()


@pytest.mark.asyncio
async def test_actor_interaction_reconstruction_preserves_tool_context(
    actor_policy: MCPBuiltinOAuthActorPolicy,
) -> None:
    manager = AgentServiceManager()
    tool_config = MagicMock()
    tool_config.set_execution_scope.return_value = False
    create_tools = AsyncMock(return_value=([], tool_config))
    reconstructed = _Agent(tool_config)

    with (
        patch(
            "xagent.web.services.agent_service_manager.create_default_tools",
            new=create_tools,
        ),
        patch(
            "xagent.web.services.agent_service_manager.create_task_tracer",
            return_value=MagicMock(),
        ),
        patch("xagent.web.sandbox_manager.get_sandbox_manager", return_value=None),
        patch(
            "xagent.web.services.agent_service_manager.AgentService",
            return_value=reconstructed,
        ),
    ):
        result = await manager.get_agent_for_task(
            42,
            task_setup_snapshot=_snapshot(
                status=TaskStatus.RUNNING,
                has_reconstructable_history=True,
                agent_config={
                    "knowledge_bases": [],
                    "skills": [],
                    "tool_categories": ["web_search", "file"],
                },
                task_llm=MagicMock(),
            ),
            task_owner_user_id=1,
            connector_runtime_turn_id="approval-turn",
            mcp_runtime_authorization_policy=actor_policy,
            task_mode=ChannelTaskMode.ACTOR_INTERACTION,
            resolved_execution_scope=None,
        )

    assert result is reconstructed
    kwargs = create_tools.await_args.kwargs
    assert kwargs["connector_runtime_turn_id"] == "approval-turn"
    assert kwargs["mcp_runtime_authorization_policy"] is actor_policy
    assert kwargs["force_mcp_tools"] is True
    assert _spec_wants_mcp(kwargs["tool_selection_spec"])
    assert not kwargs["tool_selection_spec"].includes_published_agent()


def _explicit_mcp_exclusion_snapshot(
    *,
    status: TaskStatus = TaskStatus.PENDING,
    tool_categories: list[str] | None = None,
    **kwargs: Any,
) -> TaskSetupSnapshot:
    """An override-applied snapshot that explicitly excludes the mcp category."""
    snapshot = _snapshot(
        status=status,
        agent_config={
            "knowledge_bases": [],
            "skills": [],
            # Neither the list nor the actor marker changes: an old agent may
            # never have listed "mcp", yet the override's exclusion still binds.
            "tool_categories": tool_categories
            if tool_categories is not None
            else ["web_search", "file"],
        },
        **kwargs,
    )
    return apply_task_model_override(
        snapshot,
        TaskModelOverride(
            llm=MagicMock(spec=BaseLLM),
            excluded_tool_categories=frozenset({"mcp"}),
        ),
    )


@pytest.mark.asyncio
async def test_marked_task_with_explicit_mcp_exclusion_loads_no_mcp_tools(
    actor_policy: MCPBuiltinOAuthActorPolicy,
) -> None:
    manager = AgentServiceManager()
    tool_config = MagicMock()
    tool_config.set_execution_scope.return_value = False
    create_tools = AsyncMock(return_value=([], tool_config))
    agent = _Agent(tool_config)

    with (
        patch(
            "xagent.web.services.agent_service_manager.create_default_tools",
            new=create_tools,
        ),
        patch(
            "xagent.web.services.agent_service_manager.create_task_tracer",
            return_value=MagicMock(),
        ),
        patch("xagent.web.sandbox_manager.get_sandbox_manager", return_value=None),
        patch(
            "xagent.web.services.agent_service_manager.AgentService", return_value=agent
        ),
    ):
        built = await manager.get_agent_for_task(
            42,
            task_setup_snapshot=_explicit_mcp_exclusion_snapshot(),
            task_owner_user_id=1,
            mcp_runtime_authorization_policy=actor_policy,
            resolved_execution_scope=None,
        )

    assert built is agent
    kwargs = create_tools.await_args.kwargs
    # The actor policy itself is untouched: the task stays actor-marked and
    # authorized, it merely gets fewer tools.
    assert kwargs["mcp_runtime_authorization_policy"] is actor_policy
    assert kwargs["force_mcp_tools"] is False
    assert not _spec_wants_mcp(kwargs["tool_selection_spec"])
    assert not kwargs["tool_selection_spec"].includes_mcp()
    assert not kwargs["tool_selection_spec"].includes_published_agent()


@pytest.mark.asyncio
async def test_actor_interaction_reconstruction_with_explicit_mcp_exclusion_loads_no_mcp_tools(
    actor_policy: MCPBuiltinOAuthActorPolicy,
) -> None:
    manager = AgentServiceManager()
    tool_config = MagicMock()
    tool_config.set_execution_scope.return_value = False
    create_tools = AsyncMock(return_value=([], tool_config))
    reconstructed = _Agent(tool_config)
    snapshot = _explicit_mcp_exclusion_snapshot(
        status=TaskStatus.RUNNING,
        has_reconstructable_history=True,
        task_llm=MagicMock(),
    )

    with (
        patch(
            "xagent.web.services.agent_service_manager.create_default_tools",
            new=create_tools,
        ),
        patch(
            "xagent.web.services.agent_service_manager.create_task_tracer",
            return_value=MagicMock(),
        ),
        patch("xagent.web.sandbox_manager.get_sandbox_manager", return_value=None),
        patch(
            "xagent.web.services.agent_service_manager.AgentService",
            return_value=reconstructed,
        ),
    ):
        result = await manager.get_agent_for_task(
            42,
            task_setup_snapshot=snapshot,
            task_owner_user_id=1,
            connector_runtime_turn_id="approval-turn",
            mcp_runtime_authorization_policy=actor_policy,
            task_mode=ChannelTaskMode.ACTOR_INTERACTION,
            resolved_execution_scope=None,
        )

    assert result is reconstructed
    kwargs = create_tools.await_args.kwargs
    assert kwargs["connector_runtime_turn_id"] == "approval-turn"
    assert kwargs["mcp_runtime_authorization_policy"] is actor_policy
    assert kwargs["force_mcp_tools"] is False
    assert not _spec_wants_mcp(kwargs["tool_selection_spec"])
    assert not kwargs["tool_selection_spec"].includes_published_agent()


@pytest.mark.asyncio
async def test_actor_mcp_exclusion_keeps_a_scoped_mcp_server_loading(
    actor_policy: MCPBuiltinOAuthActorPolicy,
) -> None:
    """A plain mcp exclusion leaves an explicit mcp:<server> selection alone.

    The add-back and the forced load are off, but the scoped server stays in
    the spec, so ``create_default_tools`` still loads it through
    ``_spec_wants_mcp`` (its own spec signal, not ``force_mcp_tools``).
    """
    manager = AgentServiceManager()
    tool_config = MagicMock()
    tool_config.set_execution_scope.return_value = False
    create_tools = AsyncMock(return_value=([], tool_config))
    agent = _Agent(tool_config)

    with (
        patch(
            "xagent.web.services.agent_service_manager.create_default_tools",
            new=create_tools,
        ),
        patch(
            "xagent.web.services.agent_service_manager.create_task_tracer",
            return_value=MagicMock(),
        ),
        patch("xagent.web.sandbox_manager.get_sandbox_manager", return_value=None),
        patch(
            "xagent.web.services.agent_service_manager.AgentService", return_value=agent
        ),
    ):
        built = await manager.get_agent_for_task(
            42,
            task_setup_snapshot=_explicit_mcp_exclusion_snapshot(
                tool_categories=["web_search", "mcp:foo"]
            ),
            task_owner_user_id=1,
            mcp_runtime_authorization_policy=actor_policy,
            resolved_execution_scope=None,
        )

    assert built is agent
    kwargs = create_tools.await_args.kwargs
    assert kwargs["mcp_runtime_authorization_policy"] is actor_policy
    assert kwargs["force_mcp_tools"] is False
    spec = kwargs["tool_selection_spec"]
    assert "mcp" not in spec.categories
    assert spec.mcp_servers == frozenset({"foo"})
    assert spec.includes_mcp() is True
    assert _spec_wants_mcp(spec) is True


@pytest.mark.asyncio
async def test_actor_mcp_exclusion_of_the_only_selection_yields_no_tools(
    actor_policy: MCPBuiltinOAuthActorPolicy,
) -> None:
    """["mcp"] plus an mcp exclusion stays an empty spec.

    ``with_mcp_tools`` used to re-add "mcp" to the now-empty selection, which
    is exactly what the exclusion must prevent.
    """
    manager = AgentServiceManager()
    tool_config = MagicMock()
    tool_config.set_execution_scope.return_value = False
    create_tools = AsyncMock(return_value=([], tool_config))
    agent = _Agent(tool_config)

    with (
        patch(
            "xagent.web.services.agent_service_manager.create_default_tools",
            new=create_tools,
        ),
        patch(
            "xagent.web.services.agent_service_manager.create_task_tracer",
            return_value=MagicMock(),
        ),
        patch("xagent.web.sandbox_manager.get_sandbox_manager", return_value=None),
        patch(
            "xagent.web.services.agent_service_manager.AgentService", return_value=agent
        ),
    ):
        built = await manager.get_agent_for_task(
            42,
            task_setup_snapshot=_explicit_mcp_exclusion_snapshot(
                tool_categories=["mcp"]
            ),
            task_owner_user_id=1,
            mcp_runtime_authorization_policy=actor_policy,
            resolved_execution_scope=None,
        )

    assert built is agent
    kwargs = create_tools.await_args.kwargs
    assert kwargs["mcp_runtime_authorization_policy"] is actor_policy
    assert kwargs["force_mcp_tools"] is False
    spec = kwargs["tool_selection_spec"]
    assert spec.is_none()
    assert not _spec_wants_mcp(spec)


def test_explicit_mcp_exclusion_suppresses_the_actor_add_back() -> None:
    excluded = _build_tool_selection_spec_for_task(
        {"tool_categories": ["web_search", "file"]},
        None,
        task_id=42,
        omit_published_agent_tools=True,
        include_mcp_tools=True,
        excluded_tool_categories=frozenset({"mcp"}),
    )
    assert not _spec_wants_mcp(excluded)
    assert not excluded.includes_mcp()
    assert not excluded.includes_published_agent()

    # Without the exclusion nothing changes: the actor-marked add-back still
    # puts "mcp" in the spec even though the persisted list never held it.
    unexcluded = _build_tool_selection_spec_for_task(
        {"tool_categories": ["web_search", "file"]},
        None,
        task_id=42,
        omit_published_agent_tools=True,
        include_mcp_tools=True,
    )
    assert _spec_wants_mcp(unexcluded)
    assert unexcluded.includes_mcp()


@pytest.mark.asyncio
async def test_explicit_mcp_exclusion_skips_the_mcp_creator_dispatch() -> None:
    mcp_factory = AsyncMock(return_value=[])
    config = MagicMock()

    with (
        patch.object(ToolRegistry, "_import_tool_modules"),
        patch.object(
            ToolRegistry,
            "_tool_creators",
            [(mcp_factory, frozenset({"mcp"}), "mcp")],
        ),
    ):
        config.get_tool_selection_spec.return_value = (
            _build_tool_selection_spec_for_task(
                {"tool_categories": ["web_search", "file"]},
                None,
                task_id=42,
                include_mcp_tools=True,
            )
        )
        await ToolRegistry.create_registered_tools(config)
        mcp_factory.assert_awaited_once_with(config)
        mcp_factory.reset_mock()

        config.get_tool_selection_spec.return_value = (
            _build_tool_selection_spec_for_task(
                {"tool_categories": ["web_search", "file"]},
                None,
                task_id=42,
                include_mcp_tools=True,
                excluded_tool_categories=frozenset({"mcp"}),
            )
        )
        assert await ToolRegistry.create_registered_tools(config) == []

    mcp_factory.assert_not_awaited()


@pytest.mark.asyncio
async def test_mcp_creator_does_not_scan_servers_when_mcp_is_excluded() -> None:
    """The exclusion reaches the creator's internal short-circuit as well.

    ``create_mcp_tools`` returns before ``get_mcp_server_configs()`` -- the DB
    scan + credential resolution that precedes the per-server session
    initialize (network I/O) -- so no server is contacted.
    """
    config = MagicMock()
    config.get_tool_selection_spec.return_value = _build_tool_selection_spec_for_task(
        {"tool_categories": ["web_search", "file"]},
        None,
        task_id=42,
        include_mcp_tools=True,
        excluded_tool_categories=frozenset({"mcp"}),
    )
    config.get_mcp_server_configs = AsyncMock(return_value=[])

    assert await create_mcp_tools(config) == []

    config.get_mcp_server_configs.assert_not_awaited()


@pytest.mark.asyncio
async def test_actor_interaction_reconstruction_requires_running_claim(
    actor_policy: MCPBuiltinOAuthActorPolicy,
) -> None:
    manager = AgentServiceManager()
    reconstruct = AsyncMock()

    with (
        patch.object(manager, "_reconstruct_agent_from_history", new=reconstruct),
        pytest.raises(MCPBuiltinOAuthActorPolicyRequiredError, match="reconstruction"),
    ):
        await manager.get_agent_for_task(
            42,
            task_setup_snapshot=_snapshot(
                status=TaskStatus.WAITING_FOR_USER,
                has_reconstructable_history=True,
            ),
            task_owner_user_id=1,
            mcp_runtime_authorization_policy=actor_policy,
            task_mode=ChannelTaskMode.ACTOR_INTERACTION,
            resolved_execution_scope=None,
        )

    reconstruct.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", [False, None, "true", 1, {}, []])
async def test_non_literal_true_marker_preserves_ordinary_task_behavior(
    marker: Any,
) -> None:
    manager = AgentServiceManager()
    tool_config = MagicMock()
    tool_config.set_execution_scope.return_value = False
    create_tools = AsyncMock(return_value=([], tool_config))
    agent = _Agent(tool_config)

    with (
        patch(
            "xagent.web.services.agent_service_manager.create_default_tools",
            new=create_tools,
        ),
        patch(
            "xagent.web.services.agent_service_manager.create_task_tracer",
            return_value=MagicMock(),
        ),
        patch("xagent.web.sandbox_manager.get_sandbox_manager", return_value=None),
        patch(
            "xagent.web.services.agent_service_manager.AgentService", return_value=agent
        ),
    ):
        assert (
            await manager.get_agent_for_task(
                42,
                task_setup_snapshot=_snapshot(marker=marker),
                task_owner_user_id=1,
                resolved_execution_scope=None,
            )
            is agent
        )

    assert create_tools.await_args.kwargs["mcp_runtime_authorization_policy"] is None
    assert create_tools.await_args.kwargs[
        "tool_selection_spec"
    ].includes_published_agent()


def _seed_manager_maps(manager: AgentServiceManager, agent: Any) -> None:
    manager._agents[42] = agent
    manager._agent_owner_ids[42] = 7
    manager._agent_run_ids[42] = "current-run"
    manager._agent_sandbox_keys[42] = "user:7"
    manager._agent_sandbox_providers[42] = object()
    manager._agent_scope_fingerprints[42] = None
    manager._agent_evicted_scope_fingerprints[42] = MagicMock()
    manager._mcp_actor_policies[42] = MCPBuiltinOAuthActorPolicy(
        resource_owner_key="actor:alice"
    )


def _acquire_stubbed_agent(manager: AgentServiceManager, agent: Any) -> int:
    async def build(*_args: Any, **_kwargs: Any) -> Any:
        _seed_manager_maps(manager, agent)
        return agent

    async def acquire() -> int:
        with patch.object(manager, "_get_agent_for_task_unlocked", side_effect=build):
            await manager.get_agent_for_task(
                42,
                task_setup_snapshot=_snapshot(marker=object(), run_id="current-run"),
                task_owner_user_id=1,
                resolved_execution_scope=None,
            )
        generation = manager.current_run_generation(42)
        assert generation is not None
        return generation

    return asyncio.run(acquire())


def test_remove_agent_ignores_stale_cleanup_within_the_same_run() -> None:
    """A resume re-claims its own run, so the run id cannot date a cleanup.

    An approval continuation deliberately claims the run the waiting
    checkpoint was written under -- that is what keeps the checkpoint
    readable. Both the previous turn's runtime and the continuation's then
    carry the same run id, so a late cleanup scheduled by the earlier one
    would match and evict the runtime the continuation is executing in.
    The generation is what tells the two acquisitions apart.
    """
    manager = AgentServiceManager()
    agent = MagicMock()
    _seed_manager_maps(manager, agent)
    # The continuation's acquisition; the stale cleanup below belongs to the
    # previous one, under the very same run id.
    manager._agent_run_generations[42] = 2

    manager.remove_agent(42, expected_run_id="current-run", expected_run_generation=1)

    assert manager._agents[42] is agent
    assert manager._agent_run_generations[42] == 2
    agent.cleanup_workspace.assert_not_called()


def test_remove_agent_evicts_when_the_generation_is_its_own() -> None:
    """The guard must not become fail-stuck: the owning cleanup still runs."""
    manager = AgentServiceManager()
    agent = MagicMock()
    _seed_manager_maps(manager, agent)
    manager._agent_run_generations[42] = 2

    manager.remove_agent(42, expected_run_id="current-run", expected_run_generation=2)

    assert 42 not in manager._agents
    assert 42 not in manager._agent_run_generations
    agent.cleanup_workspace.assert_called_once()


def test_get_agent_for_task_bumps_the_run_generation() -> None:
    """Each acquisition is a new generation, including a same-run resume."""
    manager = AgentServiceManager()
    agent = MagicMock()
    marker = object()

    async def acquire() -> None:
        with (
            patch.object(manager, "_get_agent_for_task_unlocked", return_value=agent),
        ):
            await manager.get_agent_for_task(
                42,
                task_setup_snapshot=_snapshot(marker=marker),
                task_owner_user_id=1,
                resolved_execution_scope=None,
            )

    assert manager.current_run_generation(42) is None
    asyncio.run(acquire())
    first = manager.current_run_generation(42)
    asyncio.run(acquire())
    second = manager.current_run_generation(42)

    assert first is not None
    # The snapshot carries one run id, so only the generation distinguishes
    # these two acquisitions -- which is the whole point of having it.
    assert second == first + 1


def test_run_generation_is_not_reused_after_runtime_eviction() -> None:
    """An old cleanup token cannot become current again after eviction."""
    manager = AgentServiceManager()
    first_agent = MagicMock()
    replacement_agent = MagicMock()

    first = _acquire_stubbed_agent(manager, first_agent)
    second = _acquire_stubbed_agent(manager, first_agent)
    manager.remove_agent(
        42,
        expected_run_id="current-run",
        expected_run_generation=second,
    )
    third = _acquire_stubbed_agent(manager, replacement_agent)

    assert len({first, second, third}) == 3

    manager.remove_agent(
        42,
        expected_run_id="current-run",
        expected_run_generation=first,
    )

    assert manager._agents[42] is replacement_agent
    assert manager.current_run_generation(42) == third
    replacement_agent.cleanup_workspace.assert_not_called()

    manager.remove_agent(
        42,
        expected_run_id="current-run",
        expected_run_generation=third,
    )

    assert 42 not in manager._agents
    assert manager.current_run_generation(42) is None
    replacement_agent.cleanup_workspace.assert_called_once()


def test_run_generation_is_not_reused_after_manager_replacement() -> None:
    """A delayed cleanup stays stale if the global manager is replaced."""
    original_manager = AgentServiceManager()
    replacement_manager = AgentServiceManager()
    original_agent = MagicMock()
    replacement_agent = MagicMock()

    original = _acquire_stubbed_agent(original_manager, original_agent)
    replacement = _acquire_stubbed_agent(replacement_manager, replacement_agent)

    assert replacement != original

    replacement_manager.remove_agent(
        42,
        expected_run_id="current-run",
        expected_run_generation=original,
    )

    assert replacement_manager._agents[42] is replacement_agent
    replacement_agent.cleanup_workspace.assert_not_called()

    replacement_manager.remove_agent(
        42,
        expected_run_id="current-run",
        expected_run_generation=replacement,
    )

    assert 42 not in replacement_manager._agents
    replacement_agent.cleanup_workspace.assert_called_once()


def test_remove_agent_ignores_stale_run_cleanup() -> None:
    manager = AgentServiceManager()
    agent = MagicMock()
    _seed_manager_maps(manager, agent)

    manager.remove_agent(42, expected_run_id="finished-run")

    assert manager._agents[42] is agent
    assert manager._agent_run_ids[42] == "current-run"
    agent.cleanup_workspace.assert_not_called()


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_remove_agent_evicts_runtime_and_retains_failed_cleanup_owner(
    cleanup_fails: bool,
) -> None:
    manager = AgentServiceManager()
    agent = MagicMock()
    if cleanup_fails:
        agent.cleanup_workspace.side_effect = OSError("directory busy")
    _seed_manager_maps(manager, agent)
    manager._cleanup_workspace_directory = MagicMock()

    if cleanup_fails:
        with pytest.raises(OSError, match="directory busy"):
            manager.remove_agent(42)
    else:
        manager.remove_agent(42)

    for runtime_map in (
        manager._agents,
        manager._agent_owner_ids,
        manager._agent_run_ids,
        manager._agent_sandbox_keys,
        manager._agent_sandbox_providers,
        manager._agent_scope_fingerprints,
        manager._agent_evicted_scope_fingerprints,
        manager._mcp_actor_policies,
    ):
        assert 42 not in runtime_map

    assert manager._agent_cleanup_owner_ids == ({42: 7} if cleanup_fails else {})

    manager.remove_agent(42)
    manager._cleanup_workspace_directory.assert_called_once_with(
        42, 7 if cleanup_fails else None, target=None
    )
    assert 42 not in manager._agent_cleanup_owner_ids


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "materialize_exception",
        "materialize_cancelled",
        "register_failure",
        "cleanup_failure",
        "replacement_during_cleanup",
        "replacement_before_raise",
        "default_mode_no_cleanup",
        "success",
        "actor_resume_reconstruct_materialize_exception",
        "actor_resume_reconstruct_materialize_cancelled",
    ],
)
async def test_actor_interaction_cleanup_matrix(
    actor_policy: MCPBuiltinOAuthActorPolicy, case: str
) -> None:
    from contextlib import ExitStack

    from xagent.web import sandbox_manager as sm
    from xagent.web.services import agent_service_manager as asm

    manager = AgentServiceManager()
    tool_config = MagicMock()
    tool_config.set_execution_scope.return_value = False
    agent = _Agent(tool_config)
    replacement = _Agent(tool_config)
    tracer = MagicMock()
    selected_ids: list[str] = []
    materialize_error: BaseException | None = None
    register_error: BaseException | None = None
    cleanup_error: BaseException | None = None
    expected_error: BaseException | None = None
    task_mode = ChannelTaskMode.ACTOR_INTERACTION
    snapshot_status = TaskStatus.RUNNING
    has_reconstructable_history = False
    reconstruct_awaited = False
    materialize_saw_agent = False
    preserved_cleanup_owner = 77
    resume_cases = {
        "actor_resume_reconstruct_materialize_exception",
        "actor_resume_reconstruct_materialize_cancelled",
    }

    if case == "materialize_exception":
        expected_error = materialize_error = RuntimeError("materialize failed")
    elif case == "materialize_cancelled":
        expected_error = materialize_error = asyncio.CancelledError("cancelled")
    elif case == "register_failure":
        selected_ids = ["f"]
        expected_error = register_error = RuntimeError("register failed")
    elif case == "cleanup_failure":
        expected_error = materialize_error = RuntimeError("post-insert failure")
        cleanup_error = RuntimeError("cleanup failed")
    elif case == "replacement_during_cleanup":
        expected_error = materialize_error = RuntimeError("post-insert failure")
    elif case == "replacement_before_raise":
        expected_error = materialize_error = RuntimeError("materialize failed")
    elif case == "default_mode_no_cleanup":
        expected_error = materialize_error = RuntimeError("materialize failed")
        task_mode = ChannelTaskMode.DEFAULT
        manager._agent_cleanup_owner_ids[42] = preserved_cleanup_owner
    elif case == "actor_resume_reconstruct_materialize_exception":
        task_mode = ChannelTaskMode.ACTOR_RESUME
        snapshot_status = TaskStatus.PAUSED
        has_reconstructable_history = True
        expected_error = materialize_error = RuntimeError(
            "materialize failed after reconstruction fallback"
        )
        manager._agent_cleanup_owner_ids[42] = preserved_cleanup_owner
    elif case == "actor_resume_reconstruct_materialize_cancelled":
        task_mode = ChannelTaskMode.ACTOR_RESUME
        snapshot_status = TaskStatus.PAUSED
        has_reconstructable_history = True
        expected_error = materialize_error = asyncio.CancelledError(
            "cancelled after reconstruction fallback"
        )
        manager._agent_cleanup_owner_ids[42] = preserved_cleanup_owner

    cleanup_calls = 0
    register_calls = 0

    def cleanup_impl() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1
        if cleanup_error is not None:
            raise cleanup_error
        if case == "replacement_during_cleanup":
            manager._agents[42] = replacement
            manager._agent_run_ids[42] = "replacement-run"

    async def materialize_impl(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal materialize_saw_agent
        materialize_saw_agent = manager._agents.get(42) is agent
        if case == "replacement_before_raise":
            manager._agents[42] = replacement
            manager._agent_run_ids[42] = "replacement-run"
        if materialize_error is not None:
            raise materialize_error
        return {}

    def register_impl(*_args: Any, **_kwargs: Any) -> None:
        nonlocal register_calls
        register_calls += 1
        if register_error is not None:
            raise register_error

    async def create_tools(*_args: Any, **_kwargs: Any) -> tuple[list[Any], Any]:
        return [], tool_config

    async def reconstruct_impl(*_args: Any, **_kwargs: Any) -> None:
        nonlocal reconstruct_awaited
        reconstruct_awaited = True
        raise RuntimeError("simulated reconstruction failure")

    with ExitStack() as stack:
        stack.enter_context(patch.object(asm, "create_default_tools", new=create_tools))
        stack.enter_context(
            patch.object(asm, "create_task_tracer", new=lambda *a, **k: tracer)
        )
        stack.enter_context(
            patch.object(sm, "get_sandbox_manager", new=lambda *a, **k: None)
        )
        stack.enter_context(
            patch.object(asm, "AgentService", new=lambda *a, **k: agent)
        )
        stack.enter_context(
            patch.object(
                asm,
                "materialize_task_execution_recovery_state",
                new=materialize_impl,
            )
        )
        stack.enter_context(
            patch.object(
                asm,
                "_selected_file_ids_from_agent_config",
                new=lambda *a, **k: selected_ids,
            )
        )
        stack.enter_context(
            patch.object(
                asm,
                "_register_selected_task_files_isolated",
                new=register_impl,
            )
        )
        stack.enter_context(patch.object(agent, "workspace", new=object()))
        stack.enter_context(patch.object(agent, "cleanup_workspace", new=cleanup_impl))
        if case in resume_cases:
            stack.enter_context(
                patch.object(
                    manager,
                    "_reconstruct_agent_from_history",
                    new=reconstruct_impl,
                )
            )
        call = manager.get_agent_for_task(
            42,
            task_setup_snapshot=_snapshot(
                status=snapshot_status,
                has_reconstructable_history=has_reconstructable_history,
                agent_config={
                    "knowledge_bases": [],
                    "skills": [],
                    "tool_categories": ["web_search", "file"],
                },
            ),
            task_owner_user_id=1,
            mcp_runtime_authorization_policy=actor_policy,
            task_mode=task_mode,
            resolved_execution_scope=None,
        )
        if expected_error is not None:
            with pytest.raises(type(expected_error)) as exc_info:
                await call
            assert exc_info.value is expected_error
            built = None
        else:
            built = await call

    if case in {
        "materialize_exception",
        "materialize_cancelled",
        "register_failure",
        "cleanup_failure",
    }:
        assert cleanup_calls == 1
        assert all(42 not in mapping for mapping in manager._runtime_bookkeeping_maps())
        assert 42 not in manager._agent_last_active_at
        assert not manager._agent_build_locks[42].locked()
        assert 42 not in manager._agent_run_generations
        assert manager._mcp_actor_policies[42] is actor_policy
        if case == "cleanup_failure":
            assert manager._agent_cleanup_owner_ids[42] == 1
        else:
            assert 42 not in manager._agent_cleanup_owner_ids
        if case == "register_failure":
            assert register_calls == 1
    elif case == "replacement_during_cleanup":
        assert cleanup_calls == 1
        assert manager._agents[42] is replacement
        assert manager._agent_run_ids[42] == "replacement-run"
        assert not manager._agent_build_locks[42].locked()
        assert 42 not in manager._agent_run_generations
        assert manager._mcp_actor_policies[42] is actor_policy
    elif case == "replacement_before_raise":
        assert cleanup_calls == 0
        assert manager._agents[42] is replacement
        assert manager._agent_run_ids[42] == "replacement-run"
        assert not manager._agent_build_locks[42].locked()
        assert manager._mcp_actor_policies[42] is actor_policy
    elif case == "default_mode_no_cleanup":
        assert cleanup_calls == 0
        assert materialize_saw_agent is True
        assert all(42 not in mapping for mapping in manager._runtime_bookkeeping_maps())
        assert 42 not in manager._agent_last_active_at
        assert not manager._agent_build_locks[42].locked()
        assert manager._mcp_actor_policies[42] is actor_policy
        assert manager._agent_cleanup_owner_ids[42] == preserved_cleanup_owner
    elif case in resume_cases:
        assert reconstruct_awaited is True
        assert materialize_saw_agent is True
        assert cleanup_calls == 0
        assert all(42 not in mapping for mapping in manager._runtime_bookkeeping_maps())
        assert 42 not in manager._agent_last_active_at
        assert not manager._agent_build_locks[42].locked()
        assert manager._mcp_actor_policies[42] is actor_policy
        assert manager._agent_cleanup_owner_ids[42] == preserved_cleanup_owner
    else:
        assert case == "success"
        assert built is agent
        assert cleanup_calls == 0
        assert manager._agents[42] is agent
        assert not manager._agent_build_locks[42].locked()
        assert 42 in manager._agent_run_generations
        assert manager._mcp_actor_policies[42] is actor_policy
