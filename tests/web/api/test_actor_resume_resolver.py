"""Resuming an actor-marked task goes through the host resume resolver.

These tests drive the real ``resume_task`` handler and the real
``AgentServiceManager.get_agent_for_task`` against an actor-marked, PAUSED
task. Only the external boundaries are replaced: the setup-snapshot loader,
tool construction, the sandbox runtime and the scheduled resumed turn.
"""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import exc as sa_exc

from xagent.web.api import websocket as websocket_api
from xagent.web.models.task import TaskStatus
from xagent.web.services import agent_service_manager as agent_runtime_service
from xagent.web.services import task_command_execution as command_execution_service
from xagent.web.services import task_execution as task_execution_service
from xagent.web.services import task_setup_snapshot as snapshot_module
from xagent.web.services.agent_service_manager import AgentServiceManager
from xagent.web.services.channel_runtime import (
    ChannelTaskMode,
    prepare_channel_task_no_commit,
)
from xagent.web.services.mcp_runtime import (
    MCPActorAuthorizationPolicy,
    MCPActorExecutionIdentity,
    MCPBuiltinOAuthActorPolicyMismatchError,
    MCPBuiltinOAuthActorPolicyRequiredError,
)
from xagent.web.services.task_actor_resume import (
    ActorResumeRefused,
    ActorResumeRequest,
    ActorResumeUnavailable,
    clear_actor_resume_resolver,
    register_actor_resume_resolver,
)
from xagent.web.services.task_auto_recovery import auto_recovery_eligibility
from xagent.web.services.task_command_execution import ResumeCommandOutcome
from xagent.web.services.task_lease_service import TaskLease
from xagent.web.services.task_runtime import (
    MCP_RUNTIME_AUTHORIZATION_POLICY_IDENTITY_KEY,
    MCP_RUNTIME_AUTHORIZATION_POLICY_REQUIRED_KEY,
    MCP_RUNTIME_AUTHORIZATION_POLICY_STDIO_KEY,
)
from xagent.web.services.task_setup_snapshot import (
    RuntimeUserFields,
    TaskSetupSnapshot,
    _TaskFields,
)

TASK_ID = 777
OWNER_ID = 9
IDENTITY = "toby:ws:1"


@pytest.fixture(autouse=True)
def _no_resolver() -> Any:
    clear_actor_resume_resolver()
    yield
    clear_actor_resume_resolver()


def _snapshot(
    *,
    status: TaskStatus = TaskStatus.PAUSED,
    marked: bool = True,
    identity: str | None = IDENTITY,
    stdio: bool = False,
) -> TaskSetupSnapshot:
    config: dict[str, Any] = {}
    if marked:
        config[MCP_RUNTIME_AUTHORIZATION_POLICY_REQUIRED_KEY] = True
        if identity is not None:
            config[MCP_RUNTIME_AUTHORIZATION_POLICY_IDENTITY_KEY] = identity
        config[MCP_RUNTIME_AUTHORIZATION_POLICY_STDIO_KEY] = stdio
    return TaskSetupSnapshot(
        task=_TaskFields(
            id=TASK_ID,
            user_id=OWNER_ID,
            status=status,
            agent_id=None,
            agent_config=config,
            model_name=None,
            compact_model_name=None,
            execution_mode="flash",
            agent_type="standard",
            run_id="run-1",
            state_version=1,
            control_state="paused",
        ),
        runtime_user=RuntimeUserFields(id=OWNER_ID, is_admin=False),
        has_reconstructable_history=True,
        task_pattern="single_call",
        task_llm=None,
        task_fast_llm=None,
        task_vision_llm=None,
        task_compact_llm=None,
        agent=None,
        agent_config=None,
        excluded_agent_id=None,
    )


class _Harness:
    def __init__(
        self, snapshot: TaskSetupSnapshot, manager: AgentServiceManager | None = None
    ) -> None:
        self.snapshot = snapshot
        self.manager = manager or AgentServiceManager()
        self.scheduled = asyncio.Event()
        self.replies: list[dict[str, Any]] = []

    async def run(self, capture: dict[str, Any] | None = None) -> Any:
        manager = self.manager
        manager._default_llm = MagicMock()
        background_manager = MagicMock()
        background_manager.running_tasks = {}
        background_manager.resume_admission_state.return_value = None
        background_manager.try_reserve_resume.return_value = (
            task_execution_service.ResumeReservationOutcome.RESERVED
        )
        transition = AsyncMock(
            return_value=SimpleNamespace(
                run_id="run-1", status=TaskStatus.PAUSED, state_version=1
            )
        )

        async def _stub_execute(**kwargs: Any) -> None:
            if capture is not None:
                capture.update(kwargs)
            self.scheduled.set()

        async def _reply(payload: dict[str, Any]) -> None:
            self.replies.append(payload)

        with ExitStack() as stack:
            for target in (
                patch.object(
                    snapshot_module,
                    "load_task_setup_snapshot_sync",
                    return_value=self.snapshot,
                ),
                patch.object(
                    agent_runtime_service, "get_agent_manager", lambda: manager
                ),
                patch.object(
                    websocket_api.task_execution_controller,
                    "transition",
                    new=transition,
                ),
                patch.object(
                    task_execution_service,
                    "background_task_manager",
                    background_manager,
                ),
                patch.object(
                    command_execution_service,
                    "task_has_live_foreign_runner",
                    return_value=False,
                ),
                patch.object(
                    task_execution_service,
                    "execute_resume_background",
                    side_effect=_stub_execute,
                ),
                patch(
                    "xagent.web.services.agent_service_manager.create_task_tracer",
                    return_value=MagicMock(),
                ),
                patch(
                    "xagent.web.services.agent_service_manager.create_default_tools",
                    new=AsyncMock(return_value=([], None)),
                ),
                patch(
                    "xagent.web.sandbox_manager.get_sandbox_manager",
                    return_value=None,
                ),
            ):
                stack.enter_context(target)
            result = await command_execution_service.resume_task(
                _reply,
                TASK_ID,
                {"user": SimpleNamespace(id=OWNER_ID, is_admin=False)},
            )
            if result.outcome is ResumeCommandOutcome.SCHEDULED:
                await asyncio.wait_for(self.scheduled.wait(), timeout=1)
        return result


def _policy(identity: str = IDENTITY, stdio: bool = False) -> Any:
    return MCPActorAuthorizationPolicy(
        resource_owner_key=identity, allow_builtin_stdio=stdio
    )


@pytest.mark.asyncio
async def test_resolver_policy_resumes_the_marked_task() -> None:
    seen: list[ActorResumeRequest] = []

    def resolver(request: ActorResumeRequest) -> Any:
        seen.append(request)
        return _policy()

    register_actor_resume_resolver(resolver)
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert seen == [
        ActorResumeRequest(
            task_id=TASK_ID,
            owner_user_id=OWNER_ID,
            run_id="run-1",
            persisted_identity=IDENTITY,
            persisted_allow_builtin_stdio=False,
        )
    ]
    assert harness.manager._mcp_actor_policies[TASK_ID] == _policy()
    assert TASK_ID in harness.manager._agents


@pytest.mark.asyncio
async def test_policy_for_another_identity_is_rejected_without_building() -> None:
    register_actor_resume_resolver(lambda request: _policy("toby:ws:other"))
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_mismatch"
    assert TASK_ID not in harness.manager._agents
    assert not harness.scheduled.is_set()


@pytest.mark.asyncio
async def test_stdio_upgrade_is_rejected_without_building() -> None:
    register_actor_resume_resolver(lambda request: _policy(stdio=True))
    harness = _Harness(_snapshot(stdio=False))

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_mismatch"
    assert TASK_ID not in harness.manager._agents


@pytest.mark.asyncio
async def test_stdio_downgrade_is_allowed() -> None:
    register_actor_resume_resolver(lambda request: _policy(stdio=False))
    harness = _Harness(_snapshot(stdio=True))

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert harness.manager._mcp_actor_policies[TASK_ID].allow_builtin_stdio is False


@pytest.mark.asyncio
async def test_no_resolver_rejects_immediately() -> None:
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_unavailable"
    assert TASK_ID not in harness.manager._agents
    assert harness.replies and harness.replies[0]["type"] == "error"


@pytest.mark.asyncio
async def test_resolver_returning_none_rejects_immediately() -> None:
    register_actor_resume_resolver(lambda request: None)
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_unavailable"


@pytest.mark.asyncio
async def test_resolver_error_rejects_immediately() -> None:
    def boom(request: ActorResumeRequest) -> Any:
        raise RuntimeError("workspace lookup failed")

    register_actor_resume_resolver(boom)
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_unavailable"
    assert TASK_ID not in harness.manager._agents
    assert "workspace lookup failed" not in str(harness.replies)


@pytest.mark.asyncio
async def test_host_refusal_rejects_immediately() -> None:
    def refuse(request: ActorResumeRequest) -> Any:
        raise ActorResumeRefused("requester left the workspace")

    register_actor_resume_resolver(refuse)
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_refused"
    assert "requester" not in str(harness.replies)


@pytest.mark.asyncio
async def test_missing_persisted_identity_is_rejected() -> None:
    calls: list[ActorResumeRequest] = []

    def resolver(request: ActorResumeRequest) -> Any:
        calls.append(request)
        return _policy()

    register_actor_resume_resolver(resolver)
    harness = _Harness(_snapshot(identity=None))

    result = await harness.run()

    assert calls == []
    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_mismatch"


@pytest.mark.asyncio
async def test_unmarked_task_never_consults_the_resolver() -> None:
    def resolver(request: ActorResumeRequest) -> Any:
        raise AssertionError("resolver must not run for an unmarked task")

    register_actor_resume_resolver(resolver)
    harness = _Harness(_snapshot(marked=False))

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.SCHEDULED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status", [TaskStatus.RUNNING, TaskStatus.COMPLETED, TaskStatus.FAILED]
)
async def test_actor_resume_mode_only_rebuilds_resumable_states(
    status: TaskStatus,
) -> None:
    manager = AgentServiceManager()
    manager._default_llm = MagicMock()
    snapshot = _snapshot(status=status)
    with pytest.raises(MCPBuiltinOAuthActorPolicyRequiredError):
        await manager.get_agent_for_task(
            TASK_ID,
            None,
            user=snapshot.runtime_user,
            task_setup_snapshot=snapshot,
            task_owner_user_id=OWNER_ID,
            mcp_runtime_authorization_policy=_policy(),
            task_mode=ChannelTaskMode.ACTOR_RESUME,
        )


@pytest.mark.asyncio
async def test_default_mode_still_refuses_paused_actor_task_with_policy() -> None:
    manager = AgentServiceManager()
    snapshot = _snapshot()
    with pytest.raises(MCPBuiltinOAuthActorPolicyRequiredError):
        await manager.get_agent_for_task(
            TASK_ID,
            None,
            user=snapshot.runtime_user,
            task_setup_snapshot=snapshot,
            task_owner_user_id=OWNER_ID,
            mcp_runtime_authorization_policy=_policy(),
        )


@pytest.mark.asyncio
async def test_actor_resume_mode_checks_stdio_itself() -> None:
    manager = AgentServiceManager()
    snapshot = _snapshot(stdio=False)
    with pytest.raises(MCPBuiltinOAuthActorPolicyMismatchError):
        await manager.get_agent_for_task(
            TASK_ID,
            None,
            user=snapshot.runtime_user,
            task_setup_snapshot=snapshot,
            task_owner_user_id=OWNER_ID,
            mcp_runtime_authorization_policy=_policy(stdio=True),
            task_mode=ChannelTaskMode.ACTOR_RESUME,
        )


def test_channel_task_selection_refuses_actor_resume_mode() -> None:
    with pytest.raises(ValueError, match="not a channel task selection mode"):
        prepare_channel_task_no_commit(
            MagicMock(),
            channel_id=1,
            external_user_id="u",
            active_task_id=TASK_ID,
            text="hi",
            channel_name=None,
            expected_owner_user_id=OWNER_ID,
            task_mode=ChannelTaskMode.ACTOR_RESUME,
        )


def _marked_channel_task() -> Any:
    return SimpleNamespace(
        source="external",
        channel_id=5,
        is_visible=False,
        agent_config={
            MCP_RUNTIME_AUTHORIZATION_POLICY_REQUIRED_KEY: True,
            "release_handover_delivery": True,
        },
    )


def test_marked_task_is_ineligible_for_auto_resume_without_a_resolver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAGENT_SHARED_TASK_EXECUTION_ENABLED", "true")

    verdict = auto_recovery_eligibility(MagicMock(), _marked_channel_task())

    assert verdict.eligible is False
    assert verdict.detail == "ineligible:actor_policy"


def test_marked_task_stays_eligible_once_a_resolver_is_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAGENT_SHARED_TASK_EXECUTION_ENABLED", "true")
    register_actor_resume_resolver(lambda request: _policy())

    verdict = auto_recovery_eligibility(MagicMock(), _marked_channel_task())

    assert verdict.eligible is True


def test_second_resolver_registration_is_a_wiring_error() -> None:
    register_actor_resume_resolver(lambda request: None)
    with pytest.raises(RuntimeError, match="already registered"):
        register_actor_resume_resolver(lambda request: None)


@pytest.mark.asyncio
async def test_second_resume_rebinds_a_changed_stdio_policy() -> None:
    answers = iter([_policy(stdio=True), _policy(stdio=False)])
    register_actor_resume_resolver(lambda request: next(answers))
    first = _Harness(_snapshot(stdio=True))
    assert (await first.run()).outcome is ResumeCommandOutcome.SCHEDULED
    assert first.manager._mcp_actor_policies[TASK_ID].allow_builtin_stdio is True
    order: list[str] = []
    tool_config = MagicMock()
    tool_config.set_mcp_runtime_authorization_policy.side_effect = lambda policy: (
        order.append("swap")
    )
    first.manager._agents[TASK_ID].tool_config = tool_config
    first.manager._agents[TASK_ID].invalidate_tools = (  # type: ignore[method-assign]
        lambda: order.append("invalidate")
    )

    second = _Harness(_snapshot(stdio=True), manager=first.manager)
    result = await second.run()

    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert first.manager._mcp_actor_policies[TASK_ID] == _policy(stdio=False)
    tool_config.set_mcp_runtime_authorization_policy.assert_called_once_with(
        _policy(stdio=False)
    )
    # The swap is followed at once by the tool invalidation that applies it.
    assert order[order.index("swap") + 1] == "invalidate"


@pytest.mark.asyncio
async def test_preseeded_wider_binding_is_replaced_in_resume_mode() -> None:
    manager = AgentServiceManager()
    manager._mcp_actor_policies[TASK_ID] = _policy(stdio=True)
    register_actor_resume_resolver(lambda request: _policy(stdio=False))

    result = await _Harness(_snapshot(stdio=True), manager=manager).run()

    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert manager._mcp_actor_policies[TASK_ID] == _policy(stdio=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "status"),
    [
        (ChannelTaskMode.DEFAULT, TaskStatus.PENDING),
        (ChannelTaskMode.ACTOR_INTERACTION, TaskStatus.RUNNING),
    ],
)
async def test_other_modes_still_refuse_a_changed_binding(
    mode: ChannelTaskMode, status: TaskStatus
) -> None:
    manager = AgentServiceManager()
    manager._mcp_actor_policies[TASK_ID] = _policy(stdio=True)
    snapshot = _snapshot(status=status, stdio=True)
    with pytest.raises(MCPBuiltinOAuthActorPolicyMismatchError):
        await manager.get_agent_for_task(
            TASK_ID,
            None,
            user=snapshot.runtime_user,
            task_setup_snapshot=snapshot,
            task_owner_user_id=OWNER_ID,
            mcp_runtime_authorization_policy=_policy(stdio=False),
            task_mode=mode,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        sa_exc.OperationalError("SELECT 1", {}, Exception("connection refused")),
        sa_exc.TimeoutError("QueuePool limit reached"),
    ],
    ids=["database-unavailable", "pool-timeout"],
)
async def test_transient_resolver_fault_defers_instead_of_rejecting(
    error: Exception,
) -> None:
    def flaky(request: ActorResumeRequest) -> Any:
        raise error

    register_actor_resume_resolver(flaky)
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.DEFERRED
    assert harness.replies == []
    assert TASK_ID not in harness.manager._agents


@pytest.mark.asyncio
async def test_resolver_unavailable_signal_defers() -> None:
    def warming_up(request: ActorResumeRequest) -> Any:
        raise ActorResumeUnavailable("auth service is starting")

    register_actor_resume_resolver(warming_up)
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.DEFERRED
    assert harness.replies == []
    assert TASK_ID not in harness.manager._agents


@pytest.mark.asyncio
async def test_waiting_for_user_actor_task_is_not_resumed_by_command() -> None:
    calls: list[ActorResumeRequest] = []

    def resolver(request: ActorResumeRequest) -> Any:
        calls.append(request)
        return _policy()

    register_actor_resume_resolver(resolver)
    harness = _Harness(_snapshot(status=TaskStatus.WAITING_FOR_USER))

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert calls == []
    assert TASK_ID not in harness.manager._agents
    assert harness.replies[0]["task"]["id"] == TASK_ID


@pytest.mark.asyncio
async def test_actor_resume_mode_refuses_waiting_for_user_directly() -> None:
    manager = AgentServiceManager()
    snapshot = _snapshot(status=TaskStatus.WAITING_FOR_USER)
    with pytest.raises(MCPBuiltinOAuthActorPolicyRequiredError):
        await manager.get_agent_for_task(
            TASK_ID,
            None,
            user=snapshot.runtime_user,
            task_setup_snapshot=snapshot,
            task_owner_user_id=OWNER_ID,
            mcp_runtime_authorization_policy=_policy(),
            task_mode=ChannelTaskMode.ACTOR_RESUME,
        )


@pytest.mark.asyncio
async def test_actor_resume_mode_requires_a_persisted_identity_directly() -> None:
    manager = AgentServiceManager()
    snapshot = _snapshot(identity=None)
    with pytest.raises(MCPBuiltinOAuthActorPolicyRequiredError):
        await manager.get_agent_for_task(
            TASK_ID,
            None,
            user=snapshot.runtime_user,
            task_setup_snapshot=snapshot,
            task_owner_user_id=OWNER_ID,
            mcp_runtime_authorization_policy=_policy(),
            task_mode=ChannelTaskMode.ACTOR_RESUME,
        )


@pytest.mark.asyncio
async def test_engine_policy_refusal_maps_to_a_terminal_rejection() -> None:
    register_actor_resume_resolver(lambda request: _policy())
    harness = _Harness(_snapshot())
    harness.manager.get_agent_for_task = AsyncMock(  # type: ignore[method-assign]
        side_effect=MCPBuiltinOAuthActorPolicyMismatchError("binding")
    )

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_mismatch"


def test_async_resolver_is_refused_at_registration() -> None:
    async def resolver(request: ActorResumeRequest) -> Any:
        return None

    with pytest.raises(TypeError, match="synchronous"):
        register_actor_resume_resolver(resolver)  # type: ignore[arg-type]


def test_registering_the_same_resolver_again_is_idempotent() -> None:
    def resolver(request: ActorResumeRequest) -> Any:
        return None

    register_actor_resume_resolver(resolver)
    register_actor_resume_resolver(resolver)


@pytest.mark.asyncio
async def test_resume_hands_the_validated_policy_to_the_scheduled_run() -> None:
    register_actor_resume_resolver(lambda request: _policy())
    harness = _Harness(_snapshot())
    seen: dict[str, Any] = {}

    result = await harness.run(capture=seen)

    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert seen["actor_resume_policy"] == _policy()


@pytest.mark.asyncio
async def test_resumed_run_binds_an_identity_from_its_own_lease_and_turn() -> None:
    manager = AgentServiceManager()
    policy = _policy()
    manager._mcp_actor_policies[TASK_ID] = policy
    tool_config = MagicMock()
    tool_config.set_mcp_actor_execution_identity.return_value = True
    agent = MagicMock()
    agent.tool_config = tool_config
    lease = TaskLease(
        task_id=TASK_ID, runner_id="r", run_id="run-9", attempt_id="attempt-3"
    )

    with patch.object(agent_runtime_service, "get_agent_manager", lambda: manager):
        task_execution_service._bind_actor_resume_execution_identity(
            agent, task_id=TASK_ID, lease=lease, turn_id="turn-5", policy=policy
        )

    tool_config.set_mcp_actor_execution_identity.assert_called_once_with(
        MCPActorExecutionIdentity(
            task_id=TASK_ID,
            run_id="run-9",
            turn_id="turn-5",
            lease_attempt_id="attempt-3",
        )
    )
    agent.invalidate_tools.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", ["other-policy", "missing"])
async def test_resumed_run_refuses_an_unvalidated_binding(bound: str) -> None:
    manager = AgentServiceManager()
    if bound == "other-policy":
        manager._mcp_actor_policies[TASK_ID] = _policy("toby:ws:other")
    agent = MagicMock()
    lease = TaskLease(
        task_id=TASK_ID, runner_id="r", run_id="run-9", attempt_id="attempt-3"
    )

    with patch.object(agent_runtime_service, "get_agent_manager", lambda: manager):
        with pytest.raises(RuntimeError, match="validated actor policy"):
            task_execution_service._bind_actor_resume_execution_identity(
                agent,
                task_id=TASK_ID,
                lease=lease,
                turn_id="turn-5",
                policy=_policy(),
            )

    agent.tool_config.set_mcp_actor_execution_identity.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_id", [None, ""])
async def test_resumed_run_without_an_exact_turn_fails_instead_of_running(
    turn_id: str | None,
) -> None:
    manager = AgentServiceManager()
    manager._mcp_actor_policies[TASK_ID] = _policy()
    agent = MagicMock()
    lease = TaskLease(
        task_id=TASK_ID, runner_id="r", run_id="run-9", attempt_id="attempt-3"
    )

    with patch.object(agent_runtime_service, "get_agent_manager", lambda: manager):
        with pytest.raises(RuntimeError, match="exact actor execution identity"):
            task_execution_service._bind_actor_resume_execution_identity(
                agent,
                task_id=TASK_ID,
                lease=lease,
                turn_id=turn_id,
                policy=_policy(),
            )

    agent.tool_config.set_mcp_actor_execution_identity.assert_not_called()


async def _run_real_resume_background(
    *, turn_id: str | None, agent_service: MagicMock | None = None
) -> tuple[MagicMock, Any]:
    from xagent.web.services.task_lease_service import (
        TaskLease,
        TaskLeaseHeartbeatOutcome,
    )
    from xagent.web.services.task_settlement_report import SettlementReport

    manager = AgentServiceManager()
    manager._mcp_actor_policies[TASK_ID] = _policy()
    lease = TaskLease(
        task_id=TASK_ID,
        runner_id="runner-a",
        run_id="run-a",
        attempt_id="attempt-a",
    )
    heartbeat_stop = asyncio.Event()

    async def transferred_heartbeat() -> TaskLeaseHeartbeatOutcome:
        await heartbeat_stop.wait()
        return TaskLeaseHeartbeatOutcome()

    heartbeat_task = asyncio.create_task(transferred_heartbeat())
    if agent_service is None:
        agent_service = MagicMock()
    tool_config = MagicMock()
    tool_config.set_mcp_actor_execution_identity.return_value = True
    agent_service.tool_config = tool_config
    agent_service.resume_execution_by_id = AsyncMock(
        return_value={"status": "completed", "success": True, "output": "ok"}
    )
    finalized: dict[str, Any] = {
        "task_title": "t",
        "task_description": "x",
        "task_execution_mode": "flash",
        "task_agent_id": None,
        "agent_name": None,
        "agent_logo_url": None,
        "final_status": TaskStatus.COMPLETED.value,
        "lease_released": True,
        "report": SettlementReport(),
        "normalized_outputs": [],
        "output": "ok",
        "late_result": False,
    }
    with ExitStack() as stack:
        for target in (
            patch.object(agent_runtime_service, "get_agent_manager", lambda: manager),
            patch.object(
                task_execution_service,
                "load_routine_history_turn_id",
                return_value=turn_id,
            ),
            patch.object(
                task_execution_service, "_finalize_resumed_task", return_value=finalized
            ),
            patch(
                "xagent.web.api.websocket.manager",
                MagicMock(broadcast_to_task=AsyncMock()),
            ),
            patch.object(
                task_execution_service.background_task_manager, "promote_resume_task"
            ),
        ):
            stack.enter_context(target)
        try:
            await task_execution_service.execute_resume_background(
                task_id=TASK_ID,
                agent_service=agent_service,
                task_owner_user_id=OWNER_ID,
                expected_run_id="run-a",
                resolved_execution_scope=None,
                preacquired_lease=lease,
                preacquired_heartbeat_stop=heartbeat_stop,
                preacquired_heartbeat_task=heartbeat_task,
                actor_resume_policy=_policy(),
            )
        finally:
            heartbeat_stop.set()
            await asyncio.gather(heartbeat_task, return_exceptions=True)
    return agent_service, tool_config


@pytest.mark.asyncio
async def test_real_resume_run_carries_the_identity_of_its_lease_and_turn() -> None:
    agent_service, tool_config = await _run_real_resume_background(turn_id="turn-5")

    tool_config.set_mcp_actor_execution_identity.assert_called_once_with(
        MCPActorExecutionIdentity(
            task_id=TASK_ID,
            run_id="run-a",
            turn_id="turn-5",
            lease_attempt_id="attempt-a",
        )
    )
    agent_service.resume_execution_by_id.assert_awaited_once()


@pytest.mark.asyncio
async def test_real_resume_run_without_a_turn_never_runs_the_agent() -> None:
    from contextlib import suppress

    agent_service = MagicMock()
    with suppress(Exception):
        await _run_real_resume_background(turn_id=None, agent_service=agent_service)

    assert agent_service.resume_execution_by_id.await_count == 0
    agent_service.tool_config.set_mcp_actor_execution_identity.assert_not_called()
